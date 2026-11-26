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

nonisolated enum EvidenceFileStoreError: LocalizedError, Equatable {
    case encodingFailed
    case fileMissing(String)
    case fileAlreadyExists(String)

    var errorDescription: String? {
        switch self {
        case .encodingFailed: "The image could not be encoded for storage."
        case .fileMissing(let name): "The evidence file \(name) is missing."
        case .fileAlreadyExists(let name): "An evidence file named \(name) already exists and was not overwritten."
        }
    }
}

actor EvidenceFileStore {
    nonisolated let rootURL: URL
    private let fileManager: FileManager

    init(rootURL: URL, fileManager: FileManager = .default) {
        self.rootURL = rootURL
        self.fileManager = fileManager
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

    /// Writes the full upright photo (JPEG) and the selected region (PNG, lossless) as NEW files:
    /// existing files are never overwritten, so the returned names belong only to this call. If
    /// the second file cannot be written, the first is removed again.
    func store(original: CGImage, region: CGImage, evidenceID: UUID, inspectionID: UUID) throws -> StoredFiles {
        let folder = directory(for: inspectionID)
        try fileManager.createDirectory(at: folder, withIntermediateDirectories: true)
        let originalName = "\(evidenceID.uuidString)-original.jpg"
        let regionName = "\(evidenceID.uuidString)-region.png"
        for name in [originalName, regionName] where fileManager.fileExists(atPath: folder.appendingPathComponent(name).path) {
            throw EvidenceFileStoreError.fileAlreadyExists(name)
        }
        let originalURL = folder.appendingPathComponent(originalName)
        try write(original, to: originalURL, type: .jpeg, quality: 0.92)
        do {
            try write(region, to: folder.appendingPathComponent(regionName), type: .png, quality: nil)
        } catch {
            try? fileManager.removeItem(at: originalURL)
            throw error
        }
        return StoredFiles(originalFileName: originalName, regionFileName: regionName)
    }

    /// Removes exactly the files returned by `store` for a record that was never saved.
    /// Callers must first check that no saved record references them.
    func removeUnsavedFiles(_ files: StoredFiles, inspectionID: UUID) throws {
        for name in [files.originalFileName, files.regionFileName] {
            let url = fileURL(named: name, inspectionID: inspectionID)
            if fileManager.fileExists(atPath: url.path) { try fileManager.removeItem(at: url) }
        }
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
        if fileManager.fileExists(atPath: folder.path) {
            try fileManager.removeItem(at: folder)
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
            try? fileManager.removeItem(at: tmp)
            throw EvidenceFileStoreError.encodingFailed
        }
        // Atomic rename so a crash never leaves a half-written evidence file. moveItem fails if
        // the destination exists, so an existing evidence file is never replaced.
        do {
            try fileManager.moveItem(at: tmp, to: url)
        } catch {
            try? fileManager.removeItem(at: tmp)
            throw error
        }
    }
}
