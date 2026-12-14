import { lazy } from "react";
import { createBrowserRouter } from "react-router";
import { AppShell } from "./layout/AppShell";
import { NotFoundPage } from "./NotFoundPage";

const DashboardPage = lazy(() => import("@/features/dashboard/DashboardPage"));
const PlaySetupPage = lazy(() => import("@/features/play/PlaySetupPage"));
const GamePage = lazy(() => import("@/features/play/GamePage"));
const PuzzlesPage = lazy(() => import("@/features/puzzles/PuzzlesPage"));
const AnalysisHomePage = lazy(() => import("@/features/analysis/AnalysisHomePage"));
const GameAnalysisPage = lazy(() => import("@/features/analysis/GameAnalysisPage"));
const OpeningsPage = lazy(() => import("@/features/openings/OpeningsPage"));
const ArenaPage = lazy(() => import("@/features/arena/ArenaPage"));
const TournamentPage = lazy(() => import("@/features/arena/TournamentPage"));
const TrainingPage = lazy(() => import("@/features/training/TrainingPage"));
const RunPage = lazy(() => import("@/features/training/RunPage"));
const ModelsPage = lazy(() => import("@/features/models/ModelsPage"));
const AboutPage = lazy(() => import("@/features/about/AboutPage"));

export const router = createBrowserRouter([
  {
    path: "/",
    element: <AppShell />,
    children: [
      { index: true, element: <DashboardPage /> },
      { path: "play", element: <PlaySetupPage /> },
      { path: "play/:gameId", element: <GamePage /> },
      { path: "games/:gameId", element: <GamePage /> },
      { path: "puzzles", element: <PuzzlesPage /> },
      { path: "analysis", element: <AnalysisHomePage /> },
      { path: "analysis/:gameId", element: <GameAnalysisPage /> },
      { path: "openings", element: <OpeningsPage /> },
      { path: "arena", element: <ArenaPage /> },
      { path: "arena/:tournamentId", element: <TournamentPage /> },
      { path: "training", element: <TrainingPage /> },
      { path: "training/runs/:runId", element: <RunPage /> },
      { path: "models", element: <ModelsPage /> },
      { path: "about", element: <AboutPage /> },
      { path: "*", element: <NotFoundPage /> },
    ],
  },
]);
