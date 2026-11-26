//
//  LargeImageMemoryTests.swift
//  AEGISTests
//
//  Runs the app's image pipeline (decode -> upright -> preview -> full-side region -> resize
//  -> Core ML -> store) on a synthetic 48 MP (8064 x 6048) JPEG with EXIF orientation 6 and
//  samples the process's physical footprint every 2 ms. On the simulator this measures the
//  host process, not an iPhone's memory limit, and SwiftUI display memory is not included.
//

import CoreGraphics
import Darwin
import Foundation
import ImageIO
import Testing
import UIKit
import UniformTypeIdentifiers
@testable import AEGIS

/// Samples `phys_footprint` on a background thread and keeps the maximum.
final class FootprintSampler: @unchecked Sendable {
    private let lock = NSLock()
    private var peak: UInt64 = 0
    private var running = true

    static func current() -> UInt64 {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let result = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count) }
        }
        return result == KERN_SUCCESS ? info.phys_footprint : 0
    }

    func start() {
        let thread = Thread { [self] in
            while lock.withLock({ running }) {
                let now = Self.current()
                lock.withLock { peak = max(peak, now); stagePeak = max(stagePeak, now) }
                usleep(2_000)
            }
        }
        thread.start()
    }

    /// Peak since the previous call (and resets it); the overall peak is kept separately.
    private var stagePeak: UInt64 = 0
    func takeStagePeak() -> UInt64 {
        lock.withLock { let p = max(stagePeak, Self.current()); stagePeak = 0; return p }
    }

    func stop() -> UInt64 {
        lock.withLock { running = false; return max(peak, Self.current()) }
    }
}

@MainActor
struct LargeImageMemoryTests {
    static let width = 8064, height = 6048

    /// A 48 MP JPEG whose stored pixels are rotated; EXIF orientation 6 makes it 8064 x 6048 upright.
    private func syntheticJPEG() throws -> Data {
        try autoreleasepool {
            let w = Self.height, h = Self.width                                      // stored rotated
            let space = try #require(CGColorSpace(name: CGColorSpace.sRGB))
            let ctx = try #require(CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: 0, space: space,
                                             bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue))
            let colors = [CGColor(red: 0.62, green: 0.6, blue: 0.58, alpha: 1), CGColor(red: 0.45, green: 0.44, blue: 0.43, alpha: 1)]
            let gradient = try #require(CGGradient(colorsSpace: space, colors: colors as CFArray, locations: [0, 1]))
            ctx.drawLinearGradient(gradient, start: .zero, end: CGPoint(x: w, y: h), options: [])
            ctx.setStrokeColor(gray: 0.15, alpha: 1)
            ctx.setLineWidth(9)
            for i in 0..<12 {
                ctx.move(to: CGPoint(x: 0, y: CGFloat(i) * CGFloat(h) / 12))
                ctx.addCurve(to: CGPoint(x: CGFloat(w), y: CGFloat(i + 1) * CGFloat(h) / 12),
                             control1: CGPoint(x: CGFloat(w) / 3, y: 0), control2: CGPoint(x: 2 * CGFloat(w) / 3, y: CGFloat(h)))
            }
            ctx.strokePath()
            let image = try #require(ctx.makeImage())
            let data = NSMutableData()
            let dest = try #require(CGImageDestinationCreateWithData(data, UTType.jpeg.identifier as CFString, 1, nil))
            let properties: [CFString: Any] = [kCGImagePropertyOrientation: NSNumber(value: 6),
                                               kCGImagePropertyTIFFDictionary: [kCGImagePropertyTIFFOrientation: NSNumber(value: 6)],
                                               kCGImageDestinationLossyCompressionQuality: NSNumber(value: 0.85)]
            CGImageDestinationAddImage(dest, image, properties as CFDictionary)
            #expect(CGImageDestinationFinalize(dest))
            return data as Data
        }
    }

    private func mb(_ bytes: UInt64) -> String { String(format: "%.0f MB", Double(bytes) / 1_048_576) }

    struct Peaks { let overall: UInt64; let decode: UInt64; let resize: UInt64 }

    /// Runs decode -> capture -> full-side region -> resize -> Core ML -> store and returns peak
    /// footprints above the starting footprint (overall and for the decode and resize stages).
    private func measure(_ label: String, decode: (Data) throws -> CGImage) async throws -> Peaks {
        let jpeg = try syntheticJPEG()
        let config = try TestFixtures.configuration()
        let classifier = try await CoreMLCrackClassifier.load(configuration: config, bundle: .main)
        // Core ML initialises its runtime on the first prediction in a process; do that before
        // the baseline so it is reported separately rather than charged to the image pipeline.
        let warmBefore = FootprintSampler.current()
        let warmSampler = FootprintSampler()
        warmSampler.start()
        _ = try await classifier.classify(region: TestFixtures.solidImage(width: 224, height: 224))
        let warmPeak = warmSampler.stop()
        print("MEMORY Core ML first prediction (\(label) test): peak +\(mb(warmPeak - min(warmPeak, warmBefore))), "
              + "retained +\(mb(FootprintSampler.current() - min(FootprintSampler.current(), warmBefore)))")
        let store = EvidenceFileStore(rootURL: temporaryDirectory())
        let baseline = FootprintSampler.current()
        let sampler = FootprintSampler()
        sampler.start()
        let clock = ContinuousClock()
        var stages: [String] = []
        var stagePeaks: [UInt64] = []
        var t = clock.now
        func mark(_ name: String) {
            let now = clock.now, footprint = FootprintSampler.current(), stagePeak = sampler.takeStagePeak()
            stagePeaks.append(stagePeak - min(baseline, stagePeak))
            stages.append("\(name) \((now - t).formatted(.units(allowed: [.milliseconds]))): stage peak +\(mb(stagePeak - min(baseline, stagePeak))), "
                          + "after +\(mb(footprint - min(baseline, footprint)))")
            t = now
        }

        let upright = try decode(jpeg)
        mark("decode+upright")
        #expect(upright.width == Self.width && upright.height == Self.height)
        let photo = CapturedPhoto(image: upright, source: .photoLibrary)
        mark("capture + 2048 px preview")
        #expect(max(photo.preview.width, photo.preview.height) == 2048)
        // Largest possible region: the full short side (6048 x 6048, 36.6 MP).
        let region = ImagePreprocessor.pixelRegion(normalizedCenter: CGPoint(x: 0.5, y: 0.5), normalizedSide: 1,
                                                   imageWidth: upright.width, imageHeight: upright.height)
        #expect(region.side == Self.height)
        let crop = try #require(ImagePreprocessor.crop(upright, to: region))
        let input = try ImagePreprocessor.modelInput(from: crop, width: config.inputWidth, height: config.inputHeight)
        mark("resize 6048->224")
        let result = try await classifier.classify(pixelBuffer: input)
        mark("Core ML")
        let files = try await store.store(original: photo.image, region: crop, evidenceID: UUID(), inspectionID: UUID())
        mark("store JPEG + PNG")
        #expect(!files.originalFileName.isEmpty)

        let peak = sampler.stop()
        let peakDelta = peak - min(peak, baseline)
        print("MEMORY 48MP \(label): peak +\(mb(peakDelta)) above \(mb(baseline)); one decoded 8064x6048 RGBA bitmap is "
              + "\(mb(UInt64(Self.width * Self.height * 4))); score \(String(format: "%.6f", result.crackScore))")
        for (i, line) in stages.enumerated() { print("MEMORY 48MP \(label) stage \(i + 1) \(line)") }
        return Peaks(overall: peakDelta, decode: stagePeaks[0], resize: stagePeaks[2])
    }

    /// Bounds shared by both paths. One decoded 48 MP bitmap is 186 MB.
    private func check(_ peaks: Peaks) {
        // Orienting needs the decoded and the rotated bitmap briefly (about 372 MB), no more.
        #expect(peaks.decode < 440 * 1_048_576, "decode peak +\(mb(peaks.decode))")
        // Resizing a 6048 px region streams strips: no second full-size copy.
        #expect(peaks.resize < 186 * 1_048_576 + 64 * 1_048_576, "resize peak +\(mb(peaks.resize))")
        // Overall, including ImageIO re-encoding the 48 MP original as JPEG (measured at up to
        // about +560 MB the first time an encoder runs in the process).
        #expect(peaks.overall < 640 * 1_048_576, "overall peak +\(mb(peaks.overall))")
    }

    /// Photo library path (the picker supplies encoded data).
    @Test(.timeLimit(.minutes(5)))
    func fortyEightMegapixelLibraryPhotoHasBoundedPeakMemory() async throws {
        check(try await measure("library") { data in
            try #require(ImagePreprocessor.uprightCGImage(fromImageData: data))
        })
    }

    /// Camera-like path (a decoded UIImage with orientation .right, redrawn upright).
    @Test(.timeLimit(.minutes(5)))
    func fortyEightMegapixelRotatedUIImageHasBoundedPeakMemory() async throws {
        check(try await measure("camera-like UIImage") { data in
            let picked = try #require(UIImage(data: data))
            #expect(picked.imageOrientation == .right, "EXIF 6 should decode as .right, got \(picked.imageOrientation.rawValue)")
            return try #require(ImagePreprocessor.uprightCGImage(from: picked))
        })
    }
}
