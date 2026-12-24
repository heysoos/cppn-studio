import "@fontsource-variable/archivo/wdth.css";
import "./themes";
import "./styles/app.css";
import "./styles/kit.css";
import "./styles/effects.css";
import "./styles/weights.css";
import "./styles/palette.css";
import "./styles/text.css";
import "./styles/history.css";
import { createRoot } from "react-dom/client";
import { App } from "./components/App";
import { Guard } from "./components/Guard";
import { Gallery } from "./kit/Gallery";
import { gate } from "./input/gate";
import { runAudit, showAudit } from "./kit/audit";
import { installHelp } from "./kit/help";
import { reportUncaught } from "./net/errors";
import { connect } from "./net/socket";
import "./state/remembered";
import { useApp } from "./state/store";
import { applyTheme, savedTheme } from "./themes";

reportUncaught(window);
gate(window); // first, so that it hears an event before anything else on the window does
const theme = savedTheme();
applyTheme(theme);
useApp.getState().setTheme(theme);
installHelp(document);
// ?kit shows the UI kit gallery instead of the app (see docs/ui-style.md).
if (new URLSearchParams(location.search).has("kit")) createRoot(document.getElementById("root")!).render(<Gallery />);
else {
  connect();
  createRoot(document.getElementById("root")!).render(
    <Guard name="The window" reload>
      <App />
    </Guard>,
  );
}
// The layout check (docs/ui-style.md): `window.cppnAudit()` in the console, or `?audit` to run it
// a few seconds after loading and outline what it finds.
Object.assign(window, { cppnAudit: () => runAudit().map(({ rule, what }) => ({ rule, what })) });
if (new URLSearchParams(location.search).has("audit")) setTimeout(showAudit, 3000);
