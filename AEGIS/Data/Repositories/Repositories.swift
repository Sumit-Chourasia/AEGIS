//
//  Repositories.swift
//  AEGIS
//
//  Repository abstractions over SwiftData. Views read with @Query; all writes go through
//  these types so rules (timestamps, immutable AI output, separate verification) live here.
//

import Foundation
import SwiftData

nonisolated enum RepositoryError: LocalizedError, Equatable {
    case emptyName
    case inspectionCompleted
    case verificationRequiresDetection
    case modificationMustChangeClassification
    case evidenceAwaitingVerification(Int)
    case severityRequiresCrack

    var errorDescription: String? {
        switch self {
        case .emptyName: "A name is required."
        case .inspectionCompleted: "This inspection is completed and can no longer be changed."
        case .verificationRequiresDetection: "Evidence must have an AI result before it can be verified."
        case .modificationMustChangeClassification: "A modified classification must differ from the AI result; use Accept instead."
        case .severityRequiresCrack: "Severity can only be recorded when the inspector classifies the region as a crack."
        case .evidenceAwaitingVerification(let count):
            "\(count) observation\(count == 1 ? " is" : "s are") still awaiting verification. Verify every observation before completing the inspection."
        }
    }
}

protocol AssetRepository {
    @discardableResult
    func createAsset(name: String, type: AssetType, locationDescription: String, notes: String) throws -> Asset
    func update(_ asset: Asset, name: String, type: AssetType, locationDescription: String, notes: String) throws
    func allAssets() throws -> [Asset]
}

protocol InspectionRepository {
    @discardableResult
    func startInspection(for asset: Asset, title: String, inspectorName: String, notes: String) throws -> Inspection
    func updateNotes(_ inspection: Inspection, notes: String) throws
    func complete(_ inspection: Inspection) throws
    @discardableResult
    func addEvidence(to inspection: Inspection, id: UUID, source: EvidenceSource, files: EvidenceFileStore.StoredFiles,
                     originalPixelSize: (width: Int, height: Int), region: PixelRegion, concreteSurfaceConfirmed: Bool,
                     classification: CrackClassification) throws -> Evidence
    @discardableResult
    func verify(_ evidence: Evidence, decision: VerificationDecision, modifiedLabel: CrackLabel?, severity: Severity,
                notes: String, inspectorName: String) throws -> Verification
    func allInspections() throws -> [Inspection]
    /// True if any saved evidence record references a file with this name.
    func isEvidenceFileReferenced(_ fileName: String) throws -> Bool
}

final class SwiftDataAssetRepository: AssetRepository {
    private let context: ModelContext
    private let clock: () -> Date

    init(context: ModelContext, clock: @escaping () -> Date = { .now }) {
        self.context = context
        self.clock = clock
    }

    @discardableResult
    func createAsset(name: String, type: AssetType, locationDescription: String, notes: String) throws -> Asset {
        let trimmed = name.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { throw RepositoryError.emptyName }
        let asset = Asset(name: trimmed, assetType: type, locationDescription: locationDescription, notes: notes, now: clock())
        context.insert(asset)
        try context.save()
        return asset
    }

    func update(_ asset: Asset, name: String, type: AssetType, locationDescription: String, notes: String) throws {
        let trimmed = name.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { throw RepositoryError.emptyName }
        asset.name = trimmed
        asset.assetType = type
        asset.locationDescription = locationDescription
        asset.notes = notes
        asset.updatedAt = clock()
        try context.save()
    }

    func allAssets() throws -> [Asset] {
        try context.fetch(FetchDescriptor<Asset>(sortBy: [SortDescriptor(\.name)]))
    }
}

final class SwiftDataInspectionRepository: InspectionRepository {
    private let context: ModelContext
    private let clock: () -> Date

    init(context: ModelContext, clock: @escaping () -> Date = { .now }) {
        self.context = context
        self.clock = clock
    }

    @discardableResult
    func startInspection(for asset: Asset, title: String, inspectorName: String, notes: String) throws -> Inspection {
        let trimmedTitle = title.trimmingCharacters(in: .whitespacesAndNewlines)
        let trimmedInspector = inspectorName.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedTitle.isEmpty, !trimmedInspector.isEmpty else { throw RepositoryError.emptyName }
        let inspection = Inspection(title: trimmedTitle, inspectorName: trimmedInspector, asset: asset, notes: notes, now: clock())
        context.insert(inspection)
        asset.updatedAt = clock()
        try context.save()
        return inspection
    }

    func updateNotes(_ inspection: Inspection, notes: String) throws {
        guard inspection.status == .inProgress else { throw RepositoryError.inspectionCompleted }
        inspection.notes = notes
        inspection.updatedAt = clock()
        try context.save()
    }

    /// Completion makes the inspection read-only, so every observation must be verified first;
    /// otherwise it could never be verified afterwards.
    func complete(_ inspection: Inspection) throws {
        guard inspection.status == .inProgress else { throw RepositoryError.inspectionCompleted }
        let pending = inspection.evidenceAwaitingVerification.count
        guard pending == 0 else { throw RepositoryError.evidenceAwaitingVerification(pending) }
        inspection.status = .completed
        inspection.completedAt = clock()
        inspection.updatedAt = clock()
        try context.save()
    }

    @discardableResult
    func addEvidence(to inspection: Inspection, id: UUID, source: EvidenceSource, files: EvidenceFileStore.StoredFiles,
                     originalPixelSize: (width: Int, height: Int), region: PixelRegion, concreteSurfaceConfirmed: Bool,
                     classification: CrackClassification) throws -> Evidence {
        guard inspection.status == .inProgress else { throw RepositoryError.inspectionCompleted }
        let evidence = Evidence(source: source, originalFileName: files.originalFileName, regionFileName: files.regionFileName,
                                originalPixelSize: originalPixelSize, region: region,
                                concreteSurfaceConfirmed: concreteSurfaceConfirmed, inspection: inspection, now: clock())
        evidence.id = id
        context.insert(evidence)
        let detection = DefectDetection(classification: classification, evidence: evidence)
        context.insert(detection)
        inspection.updatedAt = clock()
        do {
            try context.save()
        } catch {
            // Leave no half-created record behind in the context.
            context.delete(detection)
            context.delete(evidence)
            throw error
        }
        return evidence
    }

    @discardableResult
    func verify(_ evidence: Evidence, decision: VerificationDecision, modifiedLabel: CrackLabel?, severity: Severity,
                notes: String, inspectorName: String) throws -> Verification {
        guard evidence.inspection?.status != .completed else { throw RepositoryError.inspectionCompleted }
        guard let detection = evidence.primaryDetection else { throw RepositoryError.verificationRequiresDetection }
        let ai = detection.predictedLabel
        if decision == .modified, (modifiedLabel ?? ai) == ai { throw RepositoryError.modificationMustChangeClassification }
        let confirmed = Self.confirmedLabel(ai: ai, decision: decision, modifiedLabel: modifiedLabel)
        if confirmed == .noCrack, severity != .notAssessed { throw RepositoryError.severityRequiresCrack }
        if let existing = evidence.verification {
            existing.decision = decision
            existing.confirmedLabel = confirmed
            existing.severity = severity
            existing.notes = notes
            existing.inspectorName = inspectorName
            existing.verifiedAt = clock()
            evidence.inspection?.updatedAt = clock()
            try context.save()
            return existing
        }
        let verification = Verification(decision: decision, confirmedLabel: confirmed, severity: severity, notes: notes,
                                        inspectorName: inspectorName, evidence: evidence, now: clock())
        context.insert(verification)
        evidence.inspection?.updatedAt = clock()
        try context.save()
        return verification
    }

    func allInspections() throws -> [Inspection] {
        try context.fetch(FetchDescriptor<Inspection>(sortBy: [SortDescriptor(\.startedAt, order: .reverse)]))
    }

    /// The inspector's classification implied by a decision about the AI label.
    static func confirmedLabel(ai: CrackLabel, decision: VerificationDecision, modifiedLabel: CrackLabel?) -> CrackLabel {
        switch decision {
        case .accepted: ai
        case .rejected: ai == .crack ? .noCrack : .crack
        case .modified: modifiedLabel ?? ai
        }
    }

    func isEvidenceFileReferenced(_ fileName: String) throws -> Bool {
        let descriptor = FetchDescriptor<Evidence>(predicate: #Predicate {
            $0.originalFileName == fileName || $0.regionFileName == fileName
        })
        return try context.fetchCount(descriptor) > 0
    }
}
