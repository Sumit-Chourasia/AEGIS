//
//  ImagePreprocessor.swift
//  AEGIS
//
//  Pure image operations used before inference. Matches the training/export pipeline:
//  the whole inspector-selected square region is resized to the model input size (no centre
//  crop) in RGB with Pillow's bilinear filter (PillowBilinearResampler); ImageNet
//  normalisation happens inside the Core ML model.
//

import CoreGraphics
import CoreVideo
import Foundation
import ImageIO
import UIKit

nonisolated enum ImagePreprocessor {
    /// Redraws a UIImage (for example from the camera) into an upright CGImage at its full
    /// pixel resolution, so that orientation is applied once and every later step works in
    /// upright pixel coordinates.
    static func uprightCGImage(from image: UIImage) -> CGImage? {
        if let cg = image.cgImage { return oriented(cg, image.imageOrientation) }
        let pixelSize = CGSize(width: image.size.width * image.scale, height: image.size.height * image.scale)
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1
        format.opaque = true
        let rendered = UIGraphicsImageRenderer(size: pixelSize, format: format).image { _ in
            image.draw(in: CGRect(origin: .zero, size: pixelSize))
        }
        return rendered.cgImage
    }

    /// Decodes picked image data to an upright CGImage at full resolution: the stored pixels
    /// are decoded once and redrawn once with the EXIF orientation applied. (Letting ImageIO
    /// or UIKit apply the orientation keeps about three full-size bitmaps alive at once.)
    static func uprightCGImage(fromImageData data: Data) -> CGImage? {
        guard let source = CGImageSourceCreateWithData(data as CFData, [kCGImageSourceShouldCache: false] as CFDictionary),
              let stored = CGImageSourceCreateImageAtIndex(source, 0, [kCGImageSourceShouldCacheImmediately: true] as CFDictionary)
        else { return nil }
        let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any]
        let exif = (properties?[kCGImagePropertyOrientation] as? NSNumber)?.uint32Value ?? 1
        return oriented(stored, UIImage.Orientation(exif: CGImagePropertyOrientation(rawValue: exif) ?? .up))
    }

    /// Applies `orientation` by drawing into a new bitmap (exact for these 90-degree and mirror
    /// transforms; verified pixel-for-pixel in PreprocessingParityTests). The image's own RGB
    /// colour space is kept so stored evidence keeps its colours; others are drawn as sRGB.
    static func oriented(_ image: CGImage, _ orientation: UIImage.Orientation) -> CGImage? {
        if orientation == .up { return image }
        let w = image.width, h = image.height
        let swapsSides = [.left, .leftMirrored, .right, .rightMirrored].contains(orientation)
        let outW = swapsSides ? h : w, outH = swapsSides ? w : h
        let space = image.colorSpace.flatMap { $0.model == .rgb ? $0 : nil } ?? CGColorSpace(name: CGColorSpace.sRGB)
        guard let space,
              let context = CGContext(data: nil, width: outW, height: outH, bitsPerComponent: 8, bytesPerRow: 0, space: space,
                                      bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return nil }
        let width = CGFloat(outW), height = CGFloat(outH)
        var transform = CGAffineTransform.identity
        switch orientation {
        case .down, .downMirrored: transform = transform.translatedBy(x: width, y: height).rotated(by: .pi)
        case .left, .leftMirrored: transform = transform.translatedBy(x: width, y: 0).rotated(by: .pi / 2)
        case .right, .rightMirrored: transform = transform.translatedBy(x: 0, y: height).rotated(by: -.pi / 2)
        default: break
        }
        switch orientation {
        case .upMirrored, .downMirrored: transform = transform.translatedBy(x: width, y: 0).scaledBy(x: -1, y: 1)
        case .leftMirrored, .rightMirrored: transform = transform.translatedBy(x: height, y: 0).scaledBy(x: -1, y: 1)
        default: break
        }
        context.concatenate(transform)
        context.interpolationQuality = .none
        context.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
        return context.makeImage()
    }

    /// A copy no larger than `maxPixelSize` on its longest side, for display only.
    static func displayPreview(of image: CGImage, maxPixelSize: Int = 2048) -> CGImage {
        let longest = max(image.width, image.height)
        guard longest > maxPixelSize else { return image }
        let scale = Double(maxPixelSize) / Double(longest)
        let w = max(1, Int((Double(image.width) * scale).rounded())), h = max(1, Int((Double(image.height) * scale).rounded()))
        guard let space = CGColorSpace(name: CGColorSpace.sRGB),
              let context = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: 0, space: space,
                                      bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return image }
        context.interpolationQuality = .high
        context.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
        return context.makeImage() ?? image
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

    /// Resizes the whole region to `width` x `height` into a 32BGRA pixel buffer for Core ML,
    /// reproducing the Python reference (`PIL.Image.resize(size, BILINEAR)`, which torchvision's
    /// Resize also uses for PIL images). Source pixels are read as 8-bit sRGB, in row strips, so
    /// a large region is never copied whole.
    static func modelInput(from region: CGImage, width: Int, height: Int) throws -> CVPixelBuffer {
        var rgbx = [UInt8](repeating: 0, count: width * height * 4)
        let reader = try StripReader(image: region)
        try rgbx.withUnsafeMutableBufferPointer { out in
            try PillowBilinearResampler.resize(sourceWidth: region.width, sourceHeight: region.height,
                                               outputWidth: width, outputHeight: height,
                                               readRows: reader.read, output: out.baseAddress!)
        }
        var buffer: CVPixelBuffer?
        let attrs: [CFString: Any] = [kCVPixelBufferCGImageCompatibilityKey: true,
                                      kCVPixelBufferCGBitmapContextCompatibilityKey: true]
        guard CVPixelBufferCreate(kCFAllocatorDefault, width, height, kCVPixelFormatType_32BGRA,
                                  attrs as CFDictionary, &buffer) == kCVReturnSuccess, let buffer else {
            throw CrackClassifierError.preprocessingFailed
        }
        CVPixelBufferLockBaseAddress(buffer, [])
        defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
        guard let base = CVPixelBufferGetBaseAddress(buffer)?.assumingMemoryBound(to: UInt8.self) else {
            throw CrackClassifierError.preprocessingFailed
        }
        let rowBytes = CVPixelBufferGetBytesPerRow(buffer)
        rgbx.withUnsafeBufferPointer { src in
            for y in 0..<height {
                let row = base + y * rowBytes
                for x in 0..<width {
                    let i = (y * width + x) * 4
                    row[x * 4 + 0] = src[i + 2]     // B
                    row[x * 4 + 1] = src[i + 1]     // G
                    row[x * 4 + 2] = src[i + 0]     // R
                    row[x * 4 + 3] = 255
                }
            }
        }
        return buffer
    }

    /// Reads horizontal strips of an image as 8-bit RGBX in sRGB, drawn 1:1 (no interpolation).
    /// Images in other colour spaces (for example Display P3) are converted to sRGB here.
    nonisolated private struct StripReader {
        let image: CGImage
        let space: CGColorSpace

        init(image: CGImage) throws {
            guard let space = CGColorSpace(name: CGColorSpace.sRGB) else { throw CrackClassifierError.preprocessingFailed }
            self.image = image
            self.space = space
        }

        func read(firstRow: Int, rowCount: Int, into destination: UnsafeMutablePointer<UInt8>) throws {
            let width = image.width
            guard let strip = image.cropping(to: CGRect(x: 0, y: firstRow, width: width, height: rowCount)),
                  strip.width == width, strip.height == rowCount,
                  let context = CGContext(data: destination, width: width, height: rowCount, bitsPerComponent: 8,
                                          bytesPerRow: width * 4, space: space,
                                          bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)
            else { throw CrackClassifierError.preprocessingFailed }
            context.interpolationQuality = .none
            context.setBlendMode(.copy)
            context.draw(strip, in: CGRect(x: 0, y: 0, width: width, height: rowCount))
        }
    }
}

/// Bit-exact Swift port of Pillow's bilinear resampling for 8-bit RGB (libImaging/Resample.c,
/// Pillow 13: precompute_coeffs, normalize_coeffs_8bpc, the horizontal/vertical passes and the
/// pass-order rule in ImagingResampleInner). Pixels are 4 bytes (RGBX); the 4th byte is ignored.
/// Verified against PIL with ml/export/make_ios_preprocessing_fixture.py fixtures.
nonisolated enum PillowBilinearResampler {
    static let precisionBits = 32 - 8 - 2

    struct Coefficients {
        /// First source index and number of taps for each output index.
        let start: [Int]
        let count: [Int]
        /// Fixed-point weights, `kernelSize` per output index.
        let weights: [Int32]
        let kernelSize: Int
    }

    /// precompute_coeffs + normalize_coeffs_8bpc for the bilinear (triangle, support 1) filter.
    static func coefficients(inputSize: Int, outputSize: Int) -> Coefficients {
        let scale = Double(Float(inputSize) - Float(0)) / Double(outputSize)
        let filterScale = max(scale, 1.0)
        let support = 1.0 * filterScale
        let kernelSize = Int(support.rounded(.up)) * 2 + 1
        let inverseFilterScale = 1.0 / filterScale
        var start = [Int](repeating: 0, count: outputSize)
        var count = [Int](repeating: 0, count: outputSize)
        var weights = [Int32](repeating: 0, count: outputSize * kernelSize)
        var k = [Double](repeating: 0, count: kernelSize)
        for xx in 0..<outputSize {
            let center = 0.0 + (Double(xx) + 0.5) * scale
            var ww = 0.0
            var xmin = Int(center - support + 0.5)          // C (int) truncates toward zero
            if xmin < 0 { xmin = 0 }
            var xmax = Int(center + support + 0.5)
            if xmax > inputSize { xmax = inputSize }
            xmax -= xmin
            for x in 0..<kernelSize { k[x] = 0 }
            for x in 0..<xmax {
                var t = (Double(x + xmin) - center + 0.5) * inverseFilterScale
                if t < 0 { t = -t }
                let w = t < 1.0 ? 1.0 - t : 0.0
                k[x] = w
                ww += w
            }
            if ww != 0 { for x in 0..<xmax { k[x] /= ww } }
            for x in 0..<kernelSize {
                let v = k[x] * Double(1 << precisionBits)
                weights[xx * kernelSize + x] = Int32(k[x] < 0 ? -0.5 + v : 0.5 + v)
            }
            start[xx] = xmin
            count[xx] = xmax
        }
        return Coefficients(start: start, count: count, weights: weights, kernelSize: kernelSize)
    }

    @inline(__always)
    private static func clip8(_ value: Int) -> UInt8 {
        let v = value >> precisionBits
        return v < 0 ? 0 : (v > 255 ? 255 : UInt8(v))
    }

    /// One horizontal pass over `rows` rows of `inWidth` RGBX pixels.
    private static func horizontal(_ c: Coefficients, rows: Int, input: UnsafePointer<UInt8>, inWidth: Int,
                                   output: UnsafeMutablePointer<UInt8>, outWidth: Int) {
        c.weights.withUnsafeBufferPointer { kk in
            for y in 0..<rows {
                let lineIn = input + y * inWidth * 4
                let lineOut = output + y * outWidth * 4
                for xx in 0..<outWidth {
                    let xmin = c.start[xx], n = c.count[xx], k = kk.baseAddress! + xx * c.kernelSize
                    var s0 = 1 << (precisionBits - 1), s1 = s0, s2 = s0
                    for x in 0..<n {
                        let p = lineIn + (x + xmin) * 4, w = Int(k[x])
                        s0 += Int(p[0]) * w; s1 += Int(p[1]) * w; s2 += Int(p[2]) * w
                    }
                    lineOut[xx * 4] = clip8(s0); lineOut[xx * 4 + 1] = clip8(s1); lineOut[xx * 4 + 2] = clip8(s2)
                    lineOut[xx * 4 + 3] = 0
                }
            }
        }
    }

    /// Resizes `sourceWidth` x `sourceHeight` RGBX pixels, read on demand in row strips through
    /// `readRows(firstRow, rowCount, destination)`, into `output` (outputWidth x outputHeight RGBX).
    static func resize(sourceWidth inW: Int, sourceHeight inH: Int, outputWidth outW: Int, outputHeight outH: Int,
                       stripBytes: Int = 4 << 20,
                       readRows: (Int, Int, UnsafeMutablePointer<UInt8>) throws -> Void,
                       output: UnsafeMutablePointer<UInt8>) throws {
        precondition(inW > 0 && inH > 0 && outW > 0 && outH > 0)
        let needHorizontal = outW != inW, needVertical = outH != inH
        let horizontalFirst = !((inH - outH) > 0 && (inH - outH) > (inW - outW) * 2)
        let stripRows = max(1, stripBytes / (inW * 4))
        var strip = [UInt8](repeating: 0, count: min(stripRows, inH) * inW * 4)

        /// Calls `body(row, pointer)` for each source row in `first..<end`, reading strips.
        func forEachSourceRow(_ first: Int, _ end: Int, _ body: (Int, UnsafePointer<UInt8>) -> Void) throws {
            var row = first
            while row < end {
                let n = min(stripRows, end - row)
                try strip.withUnsafeMutableBufferPointer { buf in
                    try readRows(row, n, buf.baseAddress!)
                    for i in 0..<n { body(row + i, UnsafePointer(buf.baseAddress! + i * inW * 4)) }
                }
                row += n
            }
        }

        if horizontalFirst {
            // Horizontal pass on the rows the vertical pass will use, then the vertical pass.
            let vertical = needVertical ? coefficients(inputSize: inH, outputSize: outH) : nil
            let first = vertical?.start[0] ?? 0
            let end = vertical.map { $0.start[outH - 1] + $0.count[outH - 1] } ?? inH
            let midWidth = needHorizontal ? outW : inW
            var mid = [UInt8](repeating: 0, count: (end - first) * midWidth * 4)
            let horizontalCoefficients = needHorizontal ? coefficients(inputSize: inW, outputSize: outW) : nil
            try mid.withUnsafeMutableBufferPointer { m in
                try forEachSourceRow(first, end) { row, line in
                    let dst = m.baseAddress! + (row - first) * midWidth * 4
                    if let h = horizontalCoefficients {
                        horizontal(h, rows: 1, input: line, inWidth: inW, output: dst, outWidth: outW)
                    } else {
                        dst.update(from: line, count: inW * 4)
                    }
                }
            }
            guard let v = vertical else {
                mid.withUnsafeBufferPointer { output.update(from: $0.baseAddress!, count: outW * outH * 4) }
                return
            }
            mid.withUnsafeBufferPointer { m in
                v.weights.withUnsafeBufferPointer { kk in
                    for yy in 0..<outH {
                        let ymin = v.start[yy] - first, n = v.count[yy], k = kk.baseAddress! + yy * v.kernelSize
                        let lineOut = output + yy * outW * 4
                        for xx in 0..<outW {
                            var s0 = 1 << (precisionBits - 1), s1 = s0, s2 = s0
                            for y in 0..<n {
                                let p = m.baseAddress! + ((y + ymin) * outW + xx) * 4, w = Int(k[y])
                                s0 += Int(p[0]) * w; s1 += Int(p[1]) * w; s2 += Int(p[2]) * w
                            }
                            lineOut[xx * 4] = clip8(s0); lineOut[xx * 4 + 1] = clip8(s1); lineOut[xx * 4 + 2] = clip8(s2)
                            lineOut[xx * 4 + 3] = 0
                        }
                    }
                }
            }
        } else {
            // Vertical pass first (height shrinks much more than width). Integer sums are
            // accumulated row by row as strips arrive; the result is identical to summing at once.
            let v = coefficients(inputSize: inH, outputSize: outH)
            var acc = [Int](repeating: 1 << (precisionBits - 1), count: outH * inW * 3)
            try acc.withUnsafeMutableBufferPointer { a in
                try forEachSourceRow(0, inH) { row, line in
                    for yy in 0..<outH where row >= v.start[yy] && row < v.start[yy] + v.count[yy] {
                        let w = Int(v.weights[yy * v.kernelSize + row - v.start[yy]])
                        let base = a.baseAddress! + yy * inW * 3
                        for x in 0..<inW {
                            base[x * 3] += Int(line[x * 4]) * w
                            base[x * 3 + 1] += Int(line[x * 4 + 1]) * w
                            base[x * 3 + 2] += Int(line[x * 4 + 2]) * w
                        }
                    }
                }
            }
            var mid = [UInt8](repeating: 0, count: outH * inW * 4)
            for i in 0..<(outH * inW) {
                mid[i * 4] = clip8(acc[i * 3]); mid[i * 4 + 1] = clip8(acc[i * 3 + 1]); mid[i * 4 + 2] = clip8(acc[i * 3 + 2])
            }
            mid.withUnsafeBufferPointer { m in
                if needHorizontal {
                    horizontal(coefficients(inputSize: inW, outputSize: outW), rows: outH, input: m.baseAddress!,
                               inWidth: inW, output: output, outWidth: outW)
                } else {
                    output.update(from: m.baseAddress!, count: outW * outH * 4)
                }
            }
        }
    }
}

nonisolated private extension UIImage.Orientation {
    init(exif: CGImagePropertyOrientation) {
        switch exif {
        case .up: self = .up
        case .upMirrored: self = .upMirrored
        case .down: self = .down
        case .downMirrored: self = .downMirrored
        case .leftMirrored: self = .leftMirrored
        case .right: self = .right
        case .rightMirrored: self = .rightMirrored
        case .left: self = .left
        }
    }
}
