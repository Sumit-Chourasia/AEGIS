//
//  EvidenceWorkflow.swift
//  AEGIS
//
//  State for one capture: inspector-selected square region → on-device classification →
//  saving files, evidence record and immutable AI output. Verification is a separate step.
//

import CoreGraphics
import Foundation
import Observation

struct CapturedPhoto: Identifiable {
    let id = UUID()
    /// Full-resolution upright photo: used for classification and stored as evidence.
    let image: CGImage
    /// At most 2048 px on the longest side; used only for display.
    let preview: CGImage
    let source: EvidenceSource

    init(image: CGImage, source: EvidenceSource) {
        self.image = image
        self.preview = ImagePreprocessor.displayPreview(of: image)
        self.source = source
    }
}

@Observable
final class EvidenceWorkflow {
    enum Phase: Equatable {
        case selecting
        case classifying
        case classified
        case failed(String)
        case saving
        case saved
    }

    let photo: CapturedPhoto
    /// Selection centre as fractions of the image width/height.
    var normalizedCenter = CGPoint(x: 0.5, y: 0.5)
    /// Selection side as a fraction of the image's shorter side.
    var normalizedSide: CGFloat = 0.4
    /// The inspector's confirmation that the region is a close-up of a concrete surface, the
    /// only input the model was trained for. Required before analysis; it cannot be verified
    /// by the app and does not make an unsuitable image suitable.
    var concreteSurfaceConfirmed = false
    private(set) var phase: Phase = .selecting
    private(set) var classification: CrackClassification?
    /// The exact region the current classification was computed on.
    private(set) var classifiedRegion: PixelRegion?

    static let minimumSide: CGFloat = 0.05

    init(photo: CapturedPhoto) {
        self.photo = photo
    }

    var region: PixelRegion {
        ImagePreprocessor.pixelRegion(normalizedCenter: normalizedCenter, normalizedSide: normalizedSide,
                                      imageWidth: photo.image.width, imageHeight: photo.image.height)
    }

    /// True when the selection changed after classification, so the shown result is stale.
    var resultIsStale: Bool { classification != nil && classifiedRegion != region }

    func regionImage(for region: PixelRegion? = nil) -> CGImage? {
        ImagePreprocessor.crop(photo.image, to: region ?? self.region)
    }

    /// The region for on-screen display: full resolution when small, otherwise cut from the
    /// preview so a large region is not rendered at tens of megapixels.
    func displayRegionImage(for region: PixelRegion? = nil) -> CGImage? {
        let target = region ?? self.region
        guard target.side > 1024, photo.preview.width < photo.image.width else { return regionImage(for: target) }
        let scale = Double(photo.preview.width) / Double(photo.image.width)
        let rect = CGRect(x: Double(target.x) * scale, y: Double(target.y) * scale,
                          width: Double(target.side) * scale, height: Double(target.side) * scale).integral
        return photo.preview.cropping(to: rect.intersection(CGRect(x: 0, y: 0, width: photo.preview.width, height: photo.preview.height)))
    }

    static let scopeConfirmationRequired = "Confirm that the region shows a close-up of a concrete surface before analysis."

    func classify(with classifier: any CrackClassifier) async {
        guard concreteSurfaceConfirmed else {
            phase = .failed(Self.scopeConfirmationRequired)
            return
        }
        let target = region
        guard let crop = regionImage(for: target) else {
            phase = .failed(CrackClassifierError.preprocessingFailed.localizedDescription)
            return
        }
        phase = .classifying
        do {
            classification = try await classifier.classify(region: crop)
            classifiedRegion = target
            phase = .classified
        } catch {
            classification = nil
            classifiedRegion = nil
            phase = .failed(error.localizedDescription)
        }
    }

    /// Persists the original photo, the classified region and the AI result. If the record
    /// cannot be saved after the files were written, the new files are removed again, unless a
    /// saved record references them or that cannot be checked.
    func save(to inspection: Inspection, repository: any InspectionRepository, fileStore: EvidenceFileStore) async throws -> Evidence {
        guard let classification, let target = classifiedRegion, !resultIsStale,
              let crop = regionImage(for: target) else {
            throw RepositoryError.verificationRequiresDetection
        }
        phase = .saving
        let evidenceID = UUID()
        let files: EvidenceFileStore.StoredFiles
        do {
            files = try await fileStore.store(original: photo.image, region: crop, evidenceID: evidenceID,
                                              inspectionID: inspection.id)
        } catch {
            phase = .failed(error.localizedDescription)
            throw error
        }
        do {
            let evidence = try repository.addEvidence(to: inspection, id: evidenceID, source: photo.source, files: files,
                                                      originalPixelSize: (photo.image.width, photo.image.height),
                                                      region: target, concreteSurfaceConfirmed: concreteSurfaceConfirmed,
                                                      classification: classification)
            phase = .saved
            return evidence
        } catch {
            let reported = await removeFilesOfUnsavedRecord(files, inspectionID: inspection.id,
                                                            repository: repository, fileStore: fileStore, saveError: error)
            phase = .failed(reported.localizedDescription)
            throw reported
        }
    }

    /// Returns the error to report: the save error itself if cleanup succeeded, otherwise an
    /// error that also names the files left on disk.
    private func removeFilesOfUnsavedRecord(_ files: EvidenceFileStore.StoredFiles, inspectionID: UUID,
                                            repository: any InspectionRepository, fileStore: EvidenceFileStore,
                                            saveError: Error) async -> Error {
        let names = [files.originalFileName, files.regionFileName]
        let referenced: Bool
        do {
            referenced = try names.contains { try repository.isEvidenceFileReferenced($0) }
        } catch {
            return EvidenceSaveError.filesKept(reason: saveError.localizedDescription, files: names,
                                               why: "it could not be checked whether a saved record uses them")
        }
        if referenced {
            return EvidenceSaveError.filesKept(reason: saveError.localizedDescription, files: names,
                                               why: "a saved record references them")
        }
        do {
            try await fileStore.removeUnsavedFiles(files, inspectionID: inspectionID)
            return saveError
        } catch {
            return EvidenceSaveError.filesKept(reason: saveError.localizedDescription, files: names,
                                               why: "removing them failed (\(error.localizedDescription))")
        }
    }
}

nonisolated enum EvidenceSaveError: LocalizedError, Equatable {
    /// The record was not saved and its newly written files remain on disk.
    case filesKept(reason: String, files: [String], why: String)

    var errorDescription: String? {
        switch self {
        case .filesKept(let reason, let files, let why):
            "The evidence was not saved (\(reason)). Its image files \(files.joined(separator: ", ")) were kept because \(why)."
        }
    }
}
