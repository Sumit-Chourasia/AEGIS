//
//  ImagePreprocessor.swift
//  AEGIS
//
//  Pure image operations used before inference. Matches the training/export pipeline:
//  the whole inspector-selected square region is resized to the model input size (no centre
//  crop) in RGB; ImageNet normalisation happens inside the Core ML model.
//

import CoreGraphics
import CoreVideo
import Foundation
import UIKit

nonisolated enum ImagePreprocessor {
    /// Redraws a UIImage into an upright CGImage at its full pixel resolution, so that EXIF
    /// orientation is applied once and every later step works in upright pixel coordinates.
    static func uprightCGImage(from image: UIImage) -> CGImage? {
        if image.imageOrientation == .up, let cg = image.cgImage { return cg }
        let pixelSize = CGSize(width: image.size.width * image.scale, height: image.size.height * image.scale)
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1
        format.opaque = true
        let rendered = UIGraphicsImageRenderer(size: pixelSize, format: format).image { _ in
            image.draw(in: CGRect(origin: .zero, size: pixelSize))
        }
        return rendered.cgImage
    }

    /// Converts a normalised square selection (fractions of the image width/height) into an
    /// integral pixel square that lies fully inside the image.
    static func pixelRegion(normalizedCenter: CGPoint, normalizedSide: CGFloat, imageWidth: Int, imageHeight: Int) -> PixelRegion {
        let shortSide = min(imageWidth, imageHeight)
        let side = max(1, min(shortSide, Int((normalizedSide * CGFloat(shortSide)).rounded())))
        let cx = normalizedCenter.x * CGFloat(imageWidth)
        let cy = normalizedCenter.y * CGFloat(imageHeight)
        let x = min(max(0, Int((cx - CGFloat(side) / 2).rounded())), imageWidth - side)
        let y = min(max(0, Int((cy - CGFloat(side) / 2).rounded())), imageHeight - side)
        return PixelRegion(x: x, y: y, side: side)
    }

    static func crop(_ image: CGImage, to region: PixelRegion) -> CGImage? {
        guard region.x >= 0, region.y >= 0, region.side > 0,
              region.x + region.side <= image.width, region.y + region.side <= image.height else { return nil }
        return image.cropping(to: region.cgRect)
    }

    /// Resizes the whole region to `width` x `height` into a 32BGRA pixel buffer (sRGB) for
    /// Core ML. High-quality interpolation approximates the antialiased resize used in training.
    static func modelInput(from region: CGImage, width: Int, height: Int) throws -> CVPixelBuffer {
        var buffer: CVPixelBuffer?
        let attrs: [CFString: Any] = [kCVPixelBufferCGImageCompatibilityKey: true,
                                      kCVPixelBufferCGBitmapContextCompatibilityKey: true]
        guard CVPixelBufferCreate(kCFAllocatorDefault, width, height, kCVPixelFormatType_32BGRA,
                                  attrs as CFDictionary, &buffer) == kCVReturnSuccess, let buffer else {
            throw CrackClassifierError.preprocessingFailed
        }
        CVPixelBufferLockBaseAddress(buffer, [])
        defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
        guard let space = CGColorSpace(name: CGColorSpace.sRGB),
              let context = CGContext(data: CVPixelBufferGetBaseAddress(buffer), width: width, height: height,
                                      bitsPerComponent: 8, bytesPerRow: CVPixelBufferGetBytesPerRow(buffer), space: space,
                                      bitmapInfo: CGImageAlphaInfo.noneSkipFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue)
        else { throw CrackClassifierError.preprocessingFailed }
        context.interpolationQuality = .high
        context.draw(region, in: CGRect(x: 0, y: 0, width: width, height: height))
        return buffer
    }
}
