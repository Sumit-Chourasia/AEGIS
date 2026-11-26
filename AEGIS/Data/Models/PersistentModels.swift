//
//  PersistentModels.swift
//  AEGIS
//
//  SwiftData models. Images live on disk (EvidenceFileStore); records store file names only.
//  DefectDetection is the AI output and is never edited after creation. Verification is the
//  inspector's separate decision about that output.
//

import CoreGraphics
import Foundation
import SwiftData

@Model
final class Asset {
    @Attribute(.unique) var id: UUID
    var name: String
    var assetTypeRaw: String
    var locationDescription: String
    var notes: String
    var createdAt: Date
    var updatedAt: Date

    @Relationship(deleteRule: .cascade, inverse: \Inspection.asset)
    var inspections: [Inspection] = []

    init(name: String, assetType: AssetType, locationDescription: String = "", notes: String = "", now: Date = .now) {
        self.id = UUID()
        self.name = name
        self.assetTypeRaw = assetType.rawValue
        self.locationDescription = locationDescription
        self.notes = notes
        self.createdAt = now
        self.updatedAt = now
    }

    var assetType: AssetType {
        get { AssetType(rawValue: assetTypeRaw) ?? .other }
        set { assetTypeRaw = newValue.rawValue }
    }
}

@Model
final class Inspection {
    @Attribute(.unique) var id: UUID
    var title: String
    var inspectorName: String
    var statusRaw: String
    var notes: String
    var startedAt: Date
    var completedAt: Date?
    var updatedAt: Date
    var asset: Asset?

    @Relationship(deleteRule: .cascade, inverse: \Evidence.inspection)
    var evidence: [Evidence] = []

    init(title: String, inspectorName: String, asset: Asset, notes: String = "", now: Date = .now) {
        self.id = UUID()
        self.title = title
        self.inspectorName = inspectorName
        self.statusRaw = InspectionStatus.inProgress.rawValue
        self.notes = notes
        self.startedAt = now
        self.updatedAt = now
        self.asset = asset
    }

    var status: InspectionStatus {
        get { InspectionStatus(rawValue: statusRaw) ?? .inProgress }
        set { statusRaw = newValue.rawValue }
    }

    var sortedEvidence: [Evidence] { evidence.sorted { $0.capturedAt < $1.capturedAt } }
    /// Evidence that must be verified before this inspection can be completed.
    var evidenceAwaitingVerification: [Evidence] { sortedEvidence.filter { $0.observationStatus == .awaitingVerification } }
}

@Model
final class Evidence {
    @Attribute(.unique) var id: UUID
    var capturedAt: Date
    var sourceRaw: String
    /// File name of the full upright photo inside the inspection's evidence folder.
    var originalFileName: String
    /// File name of the inspector-selected region at original resolution.
    var regionFileName: String
    var originalPixelWidth: Int
    var originalPixelHeight: Int
    /// Selected region in pixels of the upright original.
    var regionX: Int
    var regionY: Int
    var regionSide: Int
    /// The inspector confirmed, before analysis, that the region is a close-up of a concrete
    /// surface (the model's training scope). A workflow safeguard, not proof of suitability.
    /// False for evidence recorded before this confirmation existed.
    var concreteSurfaceConfirmed: Bool = false
    var inspection: Inspection?

    @Relationship(deleteRule: .cascade, inverse: \DefectDetection.evidence)
    var detections: [DefectDetection] = []

    @Relationship(deleteRule: .cascade, inverse: \Verification.evidence)
    var verification: Verification?

    init(source: EvidenceSource, originalFileName: String, regionFileName: String,
         originalPixelSize: (width: Int, height: Int), region: PixelRegion, concreteSurfaceConfirmed: Bool = false,
         inspection: Inspection, now: Date = .now) {
        self.id = UUID()
        self.capturedAt = now
        self.concreteSurfaceConfirmed = concreteSurfaceConfirmed
        self.sourceRaw = source.rawValue
        self.originalFileName = originalFileName
        self.regionFileName = regionFileName
        self.originalPixelWidth = originalPixelSize.width
        self.originalPixelHeight = originalPixelSize.height
        self.regionX = region.x
        self.regionY = region.y
        self.regionSide = region.side
        self.inspection = inspection
    }

    var source: EvidenceSource { EvidenceSource(rawValue: sourceRaw) ?? .photoLibrary }
    var region: PixelRegion { PixelRegion(x: regionX, y: regionY, side: regionSide) }
    /// The first (and, in this version, only) AI result for this evidence.
    var primaryDetection: DefectDetection? { detections.min { $0.createdAt < $1.createdAt } }

    /// Derived from the AI result, the verification and the inspection status.
    var observationStatus: ObservationStatus {
        guard let detection = primaryDetection else { return .otherResolved }
        guard let verification else {
            return inspection?.status == .completed ? .closedUnverified : .awaitingVerification
        }
        if verification.confirmedLabel == .crack { return .verifiedCrack }
        return detection.predictedLabel == .crack ? .rejectedAI : .otherResolved
    }
}

/// Immutable AI output. Properties are only set by the initialiser.
@Model
final class DefectDetection {
    @Attribute(.unique) private(set) var id: UUID
    private(set) var createdAt: Date
    private(set) var modelID: String
    private(set) var modelVersion: String
    private(set) var predictedLabelRaw: String
    private(set) var crackScore: Double
    private(set) var decisionThreshold: Double
    private(set) var modelInputWidth: Int
    private(set) var modelInputHeight: Int
    private(set) var evidence: Evidence?

    init(classification: CrackClassification, evidence: Evidence) {
        self.id = UUID()
        self.createdAt = classification.createdAt
        self.modelID = classification.modelID
        self.modelVersion = classification.modelVersion
        self.predictedLabelRaw = classification.predictedLabel.rawValue
        self.crackScore = classification.crackScore
        self.decisionThreshold = classification.decisionThreshold
        self.modelInputWidth = classification.inputWidth
        self.modelInputHeight = classification.inputHeight
        self.evidence = evidence
    }

    var predictedLabel: CrackLabel { CrackLabel(rawValue: predictedLabelRaw) ?? .noCrack }
}

/// The inspector's decision about an AI result. Kept separate from DefectDetection.
@Model
final class Verification {
    @Attribute(.unique) var id: UUID
    var decisionRaw: String
    /// The inspector's classification: the AI label if accepted, the opposite if rejected,
    /// or the label the inspector chose if modified.
    var confirmedLabelRaw: String
    var severityRaw: String
    var notes: String
    var inspectorName: String
    var verifiedAt: Date
    var evidence: Evidence?

    init(decision: VerificationDecision, confirmedLabel: CrackLabel, severity: Severity, notes: String,
         inspectorName: String, evidence: Evidence, now: Date = .now) {
        self.id = UUID()
        self.decisionRaw = decision.rawValue
        self.confirmedLabelRaw = confirmedLabel.rawValue
        self.severityRaw = severity.rawValue
        self.notes = notes
        self.inspectorName = inspectorName
        self.verifiedAt = now
        self.evidence = evidence
    }

    var decision: VerificationDecision {
        get { VerificationDecision(rawValue: decisionRaw) ?? .accepted }
        set { decisionRaw = newValue.rawValue }
    }

    var confirmedLabel: CrackLabel {
        get { CrackLabel(rawValue: confirmedLabelRaw) ?? .noCrack }
        set { confirmedLabelRaw = newValue.rawValue }
    }

    var severity: Severity {
        get { Severity(rawValue: severityRaw) ?? .notAssessed }
        set { severityRaw = newValue.rawValue }
    }
}

/// A square region in pixel coordinates of an upright image.
nonisolated struct PixelRegion: Equatable, Hashable, Sendable {
    var x: Int
    var y: Int
    var side: Int

    var cgRect: CGRect { CGRect(x: x, y: y, width: side, height: side) }
}

enum AEGISSchema {
    static let models: [any PersistentModel.Type] = [Asset.self, Inspection.self, Evidence.self,
                                                     DefectDetection.self, Verification.self]
}
