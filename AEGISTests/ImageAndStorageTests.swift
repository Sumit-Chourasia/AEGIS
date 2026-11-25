//
//  ImageAndStorageTests.swift
//  AEGISTests
//

import CoreGraphics
import CoreVideo
import Foundation
import Testing
import UIKit
@testable import AEGIS

struct ImageAndStorageTests {
    @Test func pixelRegionIsSquareIntegralAndInsideTheImage() {
        let centre = ImagePreprocessor.pixelRegion(normalizedCenter: CGPoint(x: 0.5, y: 0.5), normalizedSide: 0.5,
                                                   imageWidth: 4032, imageHeight: 3024)
        #expect(centre == PixelRegion(x: 1260, y: 756, side: 1512))
        let corner = ImagePreprocessor.pixelRegion(normalizedCenter: CGPoint(x: 1, y: 0), normalizedSide: 0.25,
                                                   imageWidth: 4032, imageHeight: 3024)
        #expect(corner.x + corner.side == 4032 && corner.y == 0 && corner.side == 756)   // clamped inside
        let full = ImagePreprocessor.pixelRegion(normalizedCenter: CGPoint(x: 0.9, y: 0.9), normalizedSide: 5,
                                                 imageWidth: 300, imageHeight: 200)
        #expect(full.side == 200 && full.x + full.side <= 300 && full.y == 0)
    }

    @Test func cropReturnsTheExactRegionAndRejectsOutOfBounds() throws {
        let image = TestFixtures.solidImage(width: 400, height: 300)
        let crop = try #require(ImagePreprocessor.crop(image, to: PixelRegion(x: 50, y: 40, side: 120)))
        #expect(crop.width == 120 && crop.height == 120)
        #expect(ImagePreprocessor.crop(image, to: PixelRegion(x: 350, y: 0, side: 120)) == nil)
    }

    @Test func modelInputHasTheExactConfiguredSizeAndFormat() throws {
        let config = try TestFixtures.configuration()
        let buffer = try ImagePreprocessor.modelInput(from: TestFixtures.solidImage(width: 900, height: 900),
                                                      width: config.inputWidth, height: config.inputHeight)
        #expect(CVPixelBufferGetWidth(buffer) == 224 && CVPixelBufferGetHeight(buffer) == 224)
        #expect(CVPixelBufferGetPixelFormatType(buffer) == kCVPixelFormatType_32BGRA)
    }

    @Test func uprightConversionAppliesOrientation() throws {
        let landscape = TestFixtures.solidImage(width: 300, height: 200)
        let rotated = UIImage(cgImage: landscape, scale: 1, orientation: .right)   // displays as portrait
        let upright = try #require(ImagePreprocessor.uprightCGImage(from: rotated))
        #expect(upright.width == 200 && upright.height == 300)
    }

    @Test func evidenceFilesAreStoredOnDiskLoadedAndDeleted() async throws {
        let root = temporaryDirectory()
        let store = EvidenceFileStore(rootURL: root)
        let inspectionID = UUID(), evidenceID = UUID()
        let files = try await store.store(original: TestFixtures.solidImage(width: 640, height: 480),
                                          region: TestFixtures.solidImage(width: 200, height: 200),
                                          evidenceID: evidenceID, inspectionID: inspectionID)
        #expect(files.originalFileName == "\(evidenceID.uuidString)-original.jpg")
        let region = try await store.loadImage(named: files.regionFileName, inspectionID: inspectionID)
        #expect(region.width == 200 && region.height == 200)                          // PNG: lossless, full size
        let thumb = try await store.loadImage(named: files.originalFileName, inspectionID: inspectionID, maxPixelSize: 64)
        #expect(max(thumb.width, thumb.height) <= 64)
        let leftovers = try FileManager.default.contentsOfDirectory(atPath: root.appendingPathComponent(inspectionID.uuidString).path)
        #expect(leftovers.sorted() == [files.originalFileName, files.regionFileName].sorted())  // no temp files
        try await store.deleteFiles(for: inspectionID)
        await #expect(throws: EvidenceFileStoreError.self) {
            _ = try await store.loadImage(named: files.regionFileName, inspectionID: inspectionID)
        }
    }
}
