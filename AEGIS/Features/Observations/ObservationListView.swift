//
//  ObservationListView.swift
//  AEGIS
//
//  All recorded observations grouped by status. The status is derived from the stored AI
//  result and verification (Evidence.observationStatus); nothing extra is stored.
//

import SwiftData
import SwiftUI

struct ObservationListView: View {
    @Query(sort: \Evidence.capturedAt, order: .reverse) private var evidence: [Evidence]

    /// Unresolved groups first, then resolved ones.
    static let displayOrder: [ObservationStatus] = [.awaitingVerification, .closedUnverified, .verifiedCrack,
                                                    .rejectedAI, .otherResolved]

    var body: some View {
        Group {
            if evidence.isEmpty {
                ContentUnavailableView("No observations", systemImage: "photo.on.rectangle",
                                       description: Text("Observations appear here after evidence is saved in an inspection."))
            } else {
                List {
                    ForEach(Self.displayOrder) { status in
                        let items = evidence.filter { $0.observationStatus == status }
                        if !items.isEmpty {
                            Section {
                                ForEach(items) { item in
                                    NavigationLink(value: item) { ObservationRow(evidence: item) }
                                }
                            } header: {
                                Label("\(status.displayName) (\(items.count))", systemImage: status.systemImage)
                            } footer: {
                                if let note = Self.footnote(for: status) { Text(note) }
                            }
                        }
                    }
                }
            }
        }
        .navigationTitle("Observations")
    }

    private static func footnote(for status: ObservationStatus) -> String? {
        switch status {
        case .awaitingVerification: "Verify these before completing their inspections."
        case .closedUnverified: "Recorded before completion required verification. These inspections are read-only, so the AI result was never verified."
        case .rejectedAI: "The AI reported a crack and the inspector classified the region as no crack."
        case .verifiedCrack, .otherResolved: nil
        }
    }
}

struct ObservationRow: View {
    let evidence: Evidence

    var body: some View {
        VStack(alignment: .leading, spacing: AEGISSpacing.xs) {
            EvidenceRow(evidence: evidence)
            Text([evidence.inspection?.asset?.name, evidence.inspection?.title,
                  evidence.capturedAt.formatted(date: .abbreviated, time: .omitted)].compactMap { $0 }.joined(separator: " · "))
                .font(AEGISFont.caption)
                .foregroundStyle(.secondary)
        }
        .accessibilityElement(children: .combine)
    }
}
