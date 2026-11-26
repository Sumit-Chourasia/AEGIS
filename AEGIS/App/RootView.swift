//
//  RootView.swift
//  AEGIS
//
//  Adaptive shell: a tab bar on compact width (iPhone) and a sidebar split view on regular
//  width (iPad), with one navigation stack per section.
//

import SwiftUI

enum AppSection: String, CaseIterable, Identifiable, Hashable {
    case dashboard, assets, inspections, model

    var id: String { rawValue }

    var title: String {
        switch self {
        case .dashboard: "Dashboard"
        case .assets: "Assets"
        case .inspections: "Inspections"
        case .model: "AI Model"
        }
    }

    var systemImage: String {
        switch self {
        case .dashboard: "gauge.with.dots.needle.33percent"
        case .assets: "building.columns"
        case .inspections: "checklist"
        case .model: "cpu"
        }
    }

    @ViewBuilder @MainActor
    var rootView: some View {
        switch self {
        case .dashboard: DashboardView()
        case .assets: AssetListView()
        case .inspections: InspectionListView()
        case .model: ModelInfoView()
        }
    }
}

struct RootView: View {
    @Environment(\.horizontalSizeClass) private var sizeClass
    @Environment(AppServices.self) private var services
    @State private var tabSelection: AppSection = .dashboard
    @State private var sidebarSelection: AppSection? = .dashboard

    var body: some View {
        Group {
            if sizeClass == .regular {
                NavigationSplitView {
                    List(AppSection.allCases, selection: $sidebarSelection) { section in
                        Label(section.title, systemImage: section.systemImage).tag(section)
                            .accessibilityIdentifier("sidebar-\(section.rawValue)")
                    }
                    .navigationTitle("AEGIS")
                } detail: {
                    NavigationStack {
                        (sidebarSelection ?? .dashboard).rootView.aegisDestinations()
                    }
                    .id(sidebarSelection)
                }
            } else {
                TabView(selection: $tabSelection) {
                    ForEach(AppSection.allCases) { section in
                        NavigationStack { section.rootView.aegisDestinations() }
                            .tabItem { Label(section.title, systemImage: section.systemImage) }
                            .tag(section)
                    }
                }
            }
        }
        .safeAreaInset(edge: .top) {
            if let warning = services.persistenceWarning {
                Label(warning, systemImage: "exclamationmark.triangle.fill")
                    .font(AEGISFont.metadata)
                    .padding(AEGISSpacing.s)
                    .frame(maxWidth: .infinity)
                    .background(.yellow.opacity(0.25))
            }
        }
    }
}

/// Screens reached by value-based links that are not a persistent model. All links in a stack
/// are value-based so pushes stay in order.
enum AppRoute: Hashable {
    case observations
}

extension View {
    /// Navigation destinations shared by every section's stack.
    func aegisDestinations() -> some View {
        navigationDestination(for: Asset.self) { AssetDetailView(asset: $0) }
            .navigationDestination(for: Inspection.self) { InspectionDetailView(inspection: $0) }
            .navigationDestination(for: Evidence.self) { EvidenceDetailView(evidence: $0) }
            .navigationDestination(for: AppRoute.self) { route in
                switch route {
                case .observations: ObservationListView()
                }
            }
    }
}
