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

    var errorDescription: String? {
        switch self {
        case .emptyName: "A name is required."
        case .inspectionCompleted: "This inspection is completed and can no longer be changed."
        case .verificationRequiresDetection: "Evidence must have an AI result before it can be verified."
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
                     originalPixelSize: (width: Int, height: Int), region: PixelRegion,
                     classification: CrackClassification) throws -> Evidence
    @discardableResult
    func verify(_ evidence: Evidence, decision: VerificationDecision, modifiedLabel: CrackLabel?, severity: Severity,
                notes: String, inspectorName: String) throws -> Verification
    func allInspections() throws -> [Inspection]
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

    func complete(_ inspection: Inspection) throws {
        guard inspection.status == .inProgress else { throw RepositoryError.inspectionCompleted }
        inspection.status = .completed
        inspection.completedAt = clock()
        inspection.updatedAt = clock()
        try context.save()
    }

    @discardableResult
    func addEvidence(to inspection: Inspection, id: UUID, source: EvidenceSource, files: EvidenceFileStore.StoredFiles,
                     originalPixelSize: (width: Int, height: Int), region: PixelRegion,
                     classification: CrackClassification) throws -> Evidence {
        guard inspection.status == .inProgress else { throw RepositoryError.inspectionCompleted }
        let evidence = Evidence(source: source, originalFileName: files.originalFileName, regionFileName: files.regionFileName,
                                originalPixelSize: originalPixelSize, region: region, inspection: inspection, now: clock())
        evidence.id = id
        context.insert(evidence)
        let detection = DefectDetection(classification: classification, evidence: evidence)
        context.insert(detection)
        inspection.updatedAt = clock()
        try context.save()
        return evidence
    }

    @discardableResult
    func verify(_ evidence: Evidence, decision: VerificationDecision, modifiedLabel: CrackLabel?, severity: Severity,
                notes: String, inspectorName: String) throws -> Verification {
        guard evidence.inspection?.status != .completed else { throw RepositoryError.inspectionCompleted }
        guard let detection = evidence.primaryDetection else { throw RepositoryError.verificationRequiresDetection }
        let ai = detection.predictedLabel
        let confirmed: CrackLabel = switch decision {
        case .accepted: ai
        case .rejected: ai == .crack ? .noCrack : .crack
        case .modified: modifiedLabel ?? ai
        }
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
}
