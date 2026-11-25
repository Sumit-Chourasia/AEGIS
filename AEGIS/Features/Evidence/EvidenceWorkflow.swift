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
    let image: CGImage
    let source: EvidenceSource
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

    func classify(with classifier: any CrackClassifier) async {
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

    /// Persists the original photo, the classified region and the AI result.
    func save(to inspection: Inspection, repository: any InspectionRepository, fileStore: EvidenceFileStore) async throws -> Evidence {
        guard let classification, let target = classifiedRegion, !resultIsStale,
              let crop = regionImage(for: target) else {
            throw RepositoryError.verificationRequiresDetection
        }
        phase = .saving
        do {
            let evidenceID = UUID()
            let files = try await fileStore.store(original: photo.image, region: crop, evidenceID: evidenceID,
                                                  inspectionID: inspection.id)
            let evidence = try repository.addEvidence(to: inspection, id: evidenceID, source: photo.source, files: files,
                                                      originalPixelSize: (photo.image.width, photo.image.height),
                                                      region: target, classification: classification)
            phase = .saved
            return evidence
        } catch {
            phase = .failed(error.localizedDescription)
            throw error
        }
    }
}
