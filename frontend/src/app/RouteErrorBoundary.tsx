import { Component, type ErrorInfo, type ReactNode } from "react";
import { ErrorState } from "@/components/ui";

interface State {
  error: unknown;
}

/** Catches render errors (incl. failed lazy chunk loads) so one broken page never blanks the shell. */
export class RouteErrorBoundary extends Component<{ children: ReactNode }, State> {
  state: State = { error: null };

  static getDerivedStateFromError(error: unknown): State {
    return { error };
  }

  componentDidCatch(error: unknown, info: ErrorInfo) {
    console.error("Route error", error, info.componentStack);
  }

  render() {
    if (this.state.error) {
      return (
        <ErrorState
          title="This page crashed"
          error={this.state.error}
          onRetry={() => this.setState({ error: null })}
        />
      );
    }
    return this.props.children;
  }
}
