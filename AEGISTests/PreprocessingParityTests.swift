//
//  PreprocessingParityTests.swift
//  AEGISTests
//
//  Compares the app's preprocessing (decode -> upright -> crop -> resize to 224x224 BGRA)
//  with the Python reference (PIL bilinear resize, which training, validation and Core ML
//  evaluation all use) on synthetic images, and the resulting scores with coremltools.
//  Fixture: ml/export/make_ios_preprocessing_fixture.py. Resizing is required to be
//  bit-exact; only JPEG decoding (Apple ImageIO vs libjpeg) is allowed a measured tolerance.
//

import CoreGraphics
import CoreVideo
import Foundation
import Testing
import UIKit
@testable import AEGIS

struct PreprocessingParityTests {
    struct Case: Decodable { let reference: String; let x: Int; let y: Int; let side: Int; let expected_crack_score: Double }
    struct Rect: Decodable { let reference: String; let x: Int; let y: Int; let width: Int; let height: Int; let expected_crack_score: Double }
    struct Orientation: Decodable { let file: String; let orientation: Int }
    struct Expected: Decodable {
        let coreml_package_sha256: String
        let photo: String; let photo_width: Int; let photo_height: Int
        let exif_photo: String
        let pil_jpeg_upright_mean_abs_error: Double
        let cases: [Case]
        let rects: [Rect]
        let orientation_base: String
        let orientations: [Orientation]
        let jpeg_region: Case
    }

    struct Difference: CustomStringConvertible {
        let maxAbs: Int
        let meanAbs: Double
        /// Mean signed difference per channel (R, G, B); a channel swap shows up here.
        let meanSigned: [Double]
        var description: String {
            "max \(maxAbs), mean \(String(format: "%.3f", meanAbs)), signed R/G/B "
                + meanSigned.map { String(format: "%+.3f", $0) }.joined(separator: "/")
        }
    }

    private func expected() throws -> Expected {
        let url = try #require(TestFixtures.bundle.url(forResource: "prep_expected", withExtension: "json"))
        return try JSONDecoder().decode(Expected.self, from: Data(contentsOf: url))
    }

    private func fixtureData(_ file: String) throws -> Data {
        let name = (file as NSString).deletingPathExtension, ext = (file as NSString).pathExtension
        return try Data(contentsOf: try #require(TestFixtures.bundle.url(forResource: name, withExtension: ext)))
    }

    /// Decodes a fixture exactly as the app decodes photos picked from the library.
    private func appDecodedUpright(_ file: String) throws -> CGImage {
        try #require(ImagePreprocessor.uprightCGImage(fromImageData: try fixtureData(file)))
    }

    /// The camera path: the picker returns a UIImage, which is redrawn upright.
    private func uiImageUpright(_ file: String) throws -> CGImage {
        let image = try #require(UIImage(data: try fixtureData(file)))
        return try #require(ImagePreprocessor.uprightCGImage(from: image))
    }

    /// RGB bytes of an image, drawn 1:1 into an sRGB bitmap.
    private func rgb(_ image: CGImage) throws -> [UInt8] {
        let w = image.width, h = image.height
        var bytes = [UInt8](repeating: 0, count: w * h * 4)
        let space = try #require(CGColorSpace(name: CGColorSpace.sRGB))
        try bytes.withUnsafeMutableBytes { raw in
            let context = try #require(CGContext(data: raw.baseAddress, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                                                 space: space, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue))
            context.interpolationQuality = .none
            context.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
        }
        return stride(from: 0, to: bytes.count, by: 4).flatMap { bytes[$0..<$0 + 3] }
    }

    /// RGB bytes of the 32BGRA model input buffer (memory order B, G, R, X).
    private func rgb(_ buffer: CVPixelBuffer) -> [UInt8] {
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        let w = CVPixelBufferGetWidth(buffer), h = CVPixelBufferGetHeight(buffer), stride = CVPixelBufferGetBytesPerRow(buffer)
        let base = CVPixelBufferGetBaseAddress(buffer)!.assumingMemoryBound(to: UInt8.self)
        var out = [UInt8](); out.reserveCapacity(w * h * 3)
        for row in 0..<h {
            for col in 0..<w {
                let p = base + row * stride + col * 4
                out += [p[2], p[1], p[0]]
            }
        }
        return out
    }

    private func difference(_ a: [UInt8], _ b: [UInt8]) -> Difference {
        precondition(a.count == b.count)
        var maxAbs = 0, sumAbs = 0
        var signed = [0, 0, 0]
        for i in a.indices {
            let d = Int(a[i]) - Int(b[i])
            maxAbs = max(maxAbs, abs(d)); sumAbs += abs(d); signed[i % 3] += d
        }
        let perChannel = Double(a.count / 3)
        return Difference(maxAbs: maxAbs, meanAbs: Double(sumAbs) / Double(a.count), meanSigned: signed.map { Double($0) / perChannel })
    }

    private func fmt(_ v: Double) -> String { String(format: "%.6f", v) }

    @Test func squareRegionsAreResizedBitExactlyLikePIL() async throws {
        let fixture = try expected()
        let config = try TestFixtures.configuration()
        #expect(fixture.coreml_package_sha256 == config.coremlPackageSHA256)
        let photo = try appDecodedUpright(fixture.photo)
        #expect(photo.width == fixture.photo_width && photo.height == fixture.photo_height)
        let classifier = try await CoreMLCrackClassifier.load(configuration: config, bundle: .main)
        var maxScoreDelta = 0.0
        for item in fixture.cases {
            let region = PixelRegion(x: item.x, y: item.y, side: item.side)
            let crop = try #require(ImagePreprocessor.crop(photo, to: region))
            #expect(crop.width == item.side && crop.height == item.side)
            let input = try ImagePreprocessor.modelInput(from: crop, width: config.inputWidth, height: config.inputHeight)
            let diff = difference(rgb(input), try rgb(try TestFixtures.image(named: item.reference)))
            let result = try await classifier.classify(pixelBuffer: input)
            let expectedLabel: CrackLabel = item.expected_crack_score >= config.decisionThreshold ? .crack : .noCrack
            let delta = abs(result.crackScore - item.expected_crack_score)
            maxScoreDelta = max(maxScoreDelta, delta)
            print("PARITY square \(item.side)px at (\(item.x),\(item.y)): pixels \(diff); score swift \(fmt(result.crackScore)) "
                  + "python \(fmt(item.expected_crack_score)) |Δ| \(fmt(delta)); label \(result.predictedLabel.rawValue)/\(expectedLabel.rawValue)")
            #expect(diff.maxAbs == 0, "\(item.reference): \(diff)")
            #expect(delta <= 1e-3, "\(item.reference)")
            #expect(result.predictedLabel == expectedLabel, "\(item.reference)")
        }
        print("PARITY square max score |Δ| \(fmt(maxScoreDelta))")
    }

    /// The app only produces square regions; this checks the resampler on other shapes,
    /// including Pillow's vertical-first pass order.
    @Test func nonSquareInputsAreResizedBitExactlyLikePIL() async throws {
        let fixture = try expected()
        let config = try TestFixtures.configuration()
        let photo = try appDecodedUpright(fixture.photo)
        let classifier = try await CoreMLCrackClassifier.load(configuration: config, bundle: .main)
        for item in fixture.rects {
            let crop = try #require(photo.cropping(to: CGRect(x: item.x, y: item.y, width: item.width, height: item.height)))
            let input = try ImagePreprocessor.modelInput(from: crop, width: config.inputWidth, height: config.inputHeight)
            let diff = difference(rgb(input), try rgb(try TestFixtures.image(named: item.reference)))
            let result = try await classifier.classify(pixelBuffer: input)
            print("PARITY rect \(item.width)x\(item.height): pixels \(diff); score swift \(fmt(result.crackScore)) "
                  + "python \(fmt(item.expected_crack_score))")
            #expect(diff.maxAbs == 0, "\(item.reference): \(diff)")
            #expect(abs(result.crackScore - item.expected_crack_score) <= 1e-3, "\(item.reference)")
        }
    }

    @Test func resamplerCoefficientsMatchPillowForSpecialSizes() {
        // Identity: every output pixel takes exactly its own source pixel at full weight.
        let one = Int32(1 << PillowBilinearResampler.precisionBits)
        let identity = PillowBilinearResampler.coefficients(inputSize: 224, outputSize: 224)
        for i in 0..<224 {
            #expect(identity.start[i] == i && identity.weights[i * identity.kernelSize] == one)
            let rest = (1..<identity.kernelSize).map { identity.weights[i * identity.kernelSize + $0] }
            #expect(rest.allSatisfy { $0 == 0 })
        }
        // Downscaling widens the filter support by the scale factor.
        let down = PillowBilinearResampler.coefficients(inputSize: 6048, outputSize: 224)
        #expect(down.kernelSize == Int((6048.0 / 224.0).rounded(.up)) * 2 + 1)
    }

    @Test func allEightOrientationsAreAppliedExactly() throws {
        let fixture = try expected()
        let base = try rgb(try TestFixtures.image(named: fixture.orientation_base))
        #expect(fixture.orientations.count == 8)
        for item in fixture.orientations {
            for (path, upright) in [("library", try appDecodedUpright(item.file)), ("camera", try uiImageUpright(item.file))] {
                let diff = difference(try rgb(upright), base)
                print("PARITY orientation \(item.orientation) (\(path) path): \(upright.width)x\(upright.height), pixels \(diff)")
                #expect(upright.width == 160 && upright.height == 120, "orientation \(item.orientation), \(path)")
                #expect(diff.maxAbs == 0, "orientation \(item.orientation), \(path): \(diff)")
            }
        }
    }

    @Test func exifRotatedJPEGDiffersFromPILOnlyByDecoding() async throws {
        let fixture = try expected()
        let config = try TestFixtures.configuration()
        let upright = try appDecodedUpright(fixture.photo)
        let rotated = try appDecodedUpright(fixture.exif_photo)        // stored rotated, EXIF orientation 6
        let viaUIKit = difference(try rgb(rotated), try rgb(try uiImageUpright(fixture.exif_photo)))
        #expect(viaUIKit.maxAbs == 0, "library and camera decode paths differ: \(viaUIKit)")
        #expect(rotated.width == upright.width && rotated.height == upright.height)
        let whole = difference(try rgb(rotated), try rgb(upright))
        // Same region, decoded by ImageIO (app) and by PIL (reference).
        let j = fixture.jpeg_region
        let crop = try #require(ImagePreprocessor.crop(rotated, to: PixelRegion(x: j.x, y: j.y, side: j.side)))
        let decode = difference(try rgb(crop), try rgb(try TestFixtures.image(named: j.reference)))
        let classifier = try await CoreMLCrackClassifier.load(configuration: config, bundle: .main)
        let input = try ImagePreprocessor.modelInput(from: crop, width: config.inputWidth, height: config.inputHeight)
        let result = try await classifier.classify(pixelBuffer: input)
        print("PARITY EXIF-6 JPEG vs lossless photo: \(whole) (PIL measured mean \(fmt(fixture.pil_jpeg_upright_mean_abs_error))); "
              + "ImageIO vs PIL decode of region: \(decode); score swift \(fmt(result.crackScore)) python \(fmt(j.expected_crack_score))")
        // Orientation is right (otherwise the error would be large), and the decoders agree closely.
        #expect(whole.meanAbs < fixture.pil_jpeg_upright_mean_abs_error + 0.25, "\(whole)")
        #expect(decode.meanAbs < 0.5 && decode.meanSigned.allSatisfy { abs($0) < 0.25 }, "\(decode)")
        #expect(abs(result.crackScore - j.expected_crack_score) <= 0.01)
        #expect(result.predictedLabel == (j.expected_crack_score >= config.decisionThreshold ? .crack : .noCrack))
    }
}
