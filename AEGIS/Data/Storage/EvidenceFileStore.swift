//
//  EvidenceFileStore.swift
//  AEGIS
//
//  Stores evidence images as files (never inside SwiftData). Layout:
//    <root>/<inspection UUID>/<evidence UUID>-original.jpg
//    <root>/<inspection UUID>/<evidence UUID>-region.png
//  File IO runs on this actor, off the main thread.
//

import Foundation
import ImageIO
import UniformTypeIdentifiers
import CoreGraphics

nonisolated enum EvidenceFileStoreError: LocalizedError {
    case encodingFailed
    case fileMissing(String)

    var errorDescription: String? {
        switch self {
        case .encodingFailed: "The image could not be encoded for storage."
        case .fileMissing(let name): "The evidence file \(name) is missing."
        }
    }
}

actor EvidenceFileStore {
    nonisolated let rootURL: URL

    init(rootURL: URL) {
        self.rootURL = rootURL
    }

    /// Application Support/AEGIS/Evidence, excluded from iCloud backup is not forced: evidence
    /// is part of the inspector's record and is included in device backups.
    static func defaultRootURL() throws -> URL {
        let base = try FileManager.default.url(for: .applicationSupportDirectory, in: .userDomainMask,
                                               appropriateFor: nil, create: true)
        return base.appendingPathComponent("AEGIS/Evidence", isDirectory: true)
    }

    struct StoredFiles: Sendable {
        let originalFileName: String
        let regionFileName: String
    }

    /// Writes the full upright photo (JPEG) and the selected region (PNG, lossless).
    func store(original: CGImage, region: CGImage, evidenceID: UUID, inspectionID: UUID) throws -> StoredFiles {
        let folder = directory(for: inspectionID)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let originalName = "\(evidenceID.uuidString)-original.jpg"
        let regionName = "\(evidenceID.uuidString)-region.png"
        try write(original, to: folder.appendingPathComponent(originalName), type: .jpeg, quality: 0.92)
        try write(region, to: folder.appendingPathComponent(regionName), type: .png, quality: nil)
        return StoredFiles(originalFileName: originalName, regionFileName: regionName)
    }

    func fileURL(named name: String, inspectionID: UUID) -> URL {
        directory(for: inspectionID).appendingPathComponent(name)
    }

    /// Loads an image downsampled to at most `maxPixelSize` on its longest side.
    func loadImage(named name: String, inspectionID: UUID, maxPixelSize: Int? = nil) throws -> CGImage {
        let url = fileURL(named: name, inspectionID: inspectionID)
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil) else { throw EvidenceFileStoreError.fileMissing(name) }
        if let maxPixelSize {
            let options: [CFString: Any] = [kCGImageSourceCreateThumbnailFromImageAlways: true,
                                            kCGImageSourceCreateThumbnailWithTransform: true,
                                            kCGImageSourceThumbnailMaxPixelSize: maxPixelSize]
            if let thumb = CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary) { return thumb }
        }
        guard let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else { throw EvidenceFileStoreError.fileMissing(name) }
        return image
    }

    func deleteFiles(for inspectionID: UUID) throws {
        let folder = directory(for: inspectionID)
        if FileManager.default.fileExists(atPath: folder.path) {
            try FileManager.default.removeItem(at: folder)
        }
    }

    private func directory(for inspectionID: UUID) -> URL {
        rootURL.appendingPathComponent(inspectionID.uuidString, isDirectory: true)
    }

    private func write(_ image: CGImage, to url: URL, type: UTType, quality: Double?) throws {
        let tmp = url.deletingLastPathComponent().appendingPathComponent(".\(UUID().uuidString).tmp")
        guard let dest = CGImageDestinationCreateWithURL(tmp as CFURL, type.identifier as CFString, 1, nil) else {
            throw EvidenceFileStoreError.encodingFailed
        }
        var props: [CFString: Any] = [:]
        if let quality { props[kCGImageDestinationLossyCompressionQuality] = quality }
        CGImageDestinationAddImage(dest, image, props as CFDictionary)
        guard CGImageDestinationFinalize(dest) else {
            try? FileManager.default.removeItem(at: tmp)
            throw EvidenceFileStoreError.encodingFailed
        }
        // Atomic replace so a crash never leaves a half-written evidence file.
        _ = try FileManager.default.replaceItemAt(url, withItemAt: tmp)
    }
}
