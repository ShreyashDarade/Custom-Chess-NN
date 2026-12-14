import { useSearchParams } from "react-router";
import { PageHeader, Tabs, tabPanelProps } from "@/components/ui";
import { useDocumentTitle } from "@/lib/hooks";
import { PgnImportPanel } from "./PgnImportPanel";
import { PositionAnalysisPanel } from "./PositionAnalysisPanel";
import { RecentGamesPanel } from "./RecentGamesPanel";
import "./analysis.css";

type TabId = "position" | "import" | "games";
const TABS: { id: TabId; label: string }[] = [
  { id: "position", label: "Position" },
  { id: "import", label: "Import PGN" },
  { id: "games", label: "My games" },
];

export default function AnalysisHomePage() {
  useDocumentTitle("Analysis");
  const [params, setParams] = useSearchParams();
  const raw = params.get("tab");
  const tab: TabId = raw === "import" || raw === "games" ? raw : "position";
  return (
    <div className="an-page">
      <PageHeader
        title="Analysis"
        description="Explore any position with Stockfish and the human-move network, import PGNs, or pick a finished game to review."
      />
      <div className="an-tabs">
        <Tabs
          tabs={TABS}
          value={tab}
          onChange={(t) => setParams(t === "position" ? {} : { tab: t }, { replace: true })}
          label="Analysis mode"
          idPrefix="an"
        />
      </div>
      <div {...tabPanelProps("an", tab)} className="an-tabpanel">
        {tab === "position" && <PositionAnalysisPanel />}
        {tab === "import" && <PgnImportPanel />}
        {tab === "games" && <RecentGamesPanel />}
      </div>
    </div>
  );
}
