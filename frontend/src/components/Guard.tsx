// Holds a part of the window: when it crashes, a note takes its place and the rest goes on working.
// Without one, React takes the whole page away. The crash is logged (net/errors.ts).
import { Component, type ReactNode } from "react";
import { reportError } from "../net/errors";
import { Button } from "./controls";

type Props = {
  /** What the part is called in the note and the log. */
  name: string;
  children: ReactNode;
  /** Load the page again instead of drawing the part again: for the whole window. */
  reload?: boolean;
};

export class Guard extends Component<Props, { crashed: boolean }> {
  state = { crashed: false };

  static getDerivedStateFromError() {
    return { crashed: true };
  }

  componentDidCatch(error: unknown) {
    reportError(this.props.name, error);
  }

  render() {
    if (!this.state.crashed) return this.props.children;
    return (
      <div className="guard" role="alert">
        <span>{this.props.name} stopped working. Details are in logs/errors.log.</span>
        {this.props.reload ? (
          <Button onClick={() => location.reload()} help="Loads the window again. The project stays open.">
            Reload
          </Button>
        ) : (
          <Button onClick={() => this.setState({ crashed: false })} help="Shows this part again. The project is not affected.">
            Try again
          </Button>
        )}
      </div>
    );
  }
}
