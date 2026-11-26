//
//  DashboardView.swift
//  AEGIS
//
//  Summary of stored data. All numbers come from SwiftData queries.
//

import SwiftData
import SwiftUI

struct DashboardView: View {
    @Query(sort: \Asset.name) private var assets: [Asset]
    @Query(sort: \Inspection.updatedAt, order: .reverse) private var inspections: [Inspection]
    @Query private var evidence: [Evidence]
    @Query private var verifications: [Verification]
    @State private var showingNewAsset = false

    private var activeInspections: Int { inspections.filter { $0.status == .inProgress }.count }
    private var awaitingVerification: Int { evidence.filter { $0.observationStatus == .awaitingVerification }.count }
    private var highPriority: Int {
        verifications.filter { $0.confirmedLabel == .crack && $0.severity.isHighPriority }.count
    }

    var body: some View {
        Group {
            if assets.isEmpty {
                ContentUnavailableView {
                    Label("No assets yet", systemImage: "building.columns")
                } description: {
                    Text("Add an infrastructure asset to start recording inspections.")
                } actions: {
                    Button("Add Asset") { showingNewAsset = true }
                        .buttonStyle(.borderedProminent)
                }
            } else {
                List {
                    Section {
                        LazyVGrid(columns: [GridItem(.adaptive(minimum: 150), spacing: AEGISSpacing.m)],
                                  spacing: AEGISSpacing.m) {
                            MetricTile(title: "Assets", value: assets.count, systemImage: "building.columns")
                            MetricTile(title: "Active inspections", value: activeInspections, systemImage: "checklist")
                            MetricTile(title: "Awaiting verification", value: awaitingVerification,
                                       systemImage: "person.crop.circle.badge.questionmark", tint: AEGISColor.pending)
                            MetricTile(title: "High-priority findings", value: highPriority,
                                       systemImage: "exclamationmark.triangle", tint: AEGISColor.crack)
                        }
                        .listRowInsets(EdgeInsets())
                        .listRowBackground(Color.clear)
                    }
                    Section("Observations") {
                        NavigationLink(value: AppRoute.observations) {
                            LabeledContent {
                                Text(evidence.count, format: .number)
                            } label: {
                                Label("All observations by status", systemImage: "list.bullet.rectangle")
                            }
                        }
                        .accessibilityIdentifier("observationsLink")
                    }
                    Section("Recent inspections") {
                        if inspections.isEmpty {
                            Text("No inspections yet. Open an asset to start one.")
                                .foregroundStyle(.secondary)
                        } else {
                            ForEach(inspections.prefix(5)) { inspection in
                                NavigationLink(value: inspection) { InspectionRow(inspection: inspection) }
                            }
                        }
                    }
                    Section { AIAssistanceNotice() }
                }
            }
        }
        .navigationTitle("Dashboard")
        .sheet(isPresented: $showingNewAsset) { NavigationStack { AssetEditorView(asset: nil) } }
    }
}
