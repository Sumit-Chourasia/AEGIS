//
//  DomainTypes.swift
//  AEGIS
//
//  Value types shared by the data layer, services and features. SwiftData models store
//  these as raw strings so stored data stays readable and predicates stay simple.
//

import Foundation

nonisolated enum AssetType: String, Codable, CaseIterable, Identifiable, Sendable {
    case bridge, building, tunnel, retainingWall, culvert, pavement, dam, other

    var id: String { rawValue }

    var displayName: String {
        switch self {
        case .bridge: "Bridge"
        case .building: "Building"
        case .tunnel: "Tunnel"
        case .retainingWall: "Retaining wall"
        case .culvert: "Culvert"
        case .pavement: "Pavement"
        case .dam: "Dam"
        case .other: "Other"
        }
    }

    var systemImage: String {
        switch self {
        case .bridge: "road.lanes"
        case .building: "building.2"
        case .tunnel: "circle.bottomhalf.filled"
        case .retainingWall: "square.stack.3d.up"
        case .culvert: "drop"
        case .pavement: "square.grid.3x3"
        case .dam: "water.waves"
        case .other: "cube"
        }
    }
}

nonisolated enum InspectionStatus: String, Codable, CaseIterable, Sendable {
    case inProgress, completed

    var displayName: String { self == .inProgress ? "In progress" : "Completed" }
}

nonisolated enum EvidenceSource: String, Codable, CaseIterable, Sendable {
    case camera, photoLibrary

    var displayName: String { self == .camera ? "Camera" : "Photo library" }
}

/// The two classes the bundled model was trained on, in the model's label strings.
nonisolated enum CrackLabel: String, Codable, CaseIterable, Identifiable, Sendable {
    case crack = "crack"
    case noCrack = "no_crack"

    var id: String { rawValue }
    var displayName: String { self == .crack ? "Crack" : "No crack" }
}

nonisolated enum VerificationDecision: String, Codable, CaseIterable, Identifiable, Sendable {
    /// The inspector agrees with the AI classification.
    case accepted
    /// The inspector disagrees with the AI classification.
    case rejected
    /// The inspector records a corrected classification.
    case modified

    var id: String { rawValue }

    var displayName: String {
        switch self {
        case .accepted: "Accept AI result"
        case .rejected: "Reject AI result"
        case .modified: "Modify classification"
        }
    }
}

nonisolated enum Severity: String, Codable, CaseIterable, Identifiable, Sendable {
    case notAssessed, low, medium, high, critical

    var id: String { rawValue }

    var displayName: String {
        switch self {
        case .notAssessed: "Not assessed"
        case .low: "Low"
        case .medium: "Medium"
        case .high: "High"
        case .critical: "Critical"
        }
    }

    var isHighPriority: Bool { self == .high || self == .critical }
}
