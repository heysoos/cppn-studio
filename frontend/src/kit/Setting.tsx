// One setting from its spec (settings/spec.ts): the kind picks the control, the spec gives the
// label, range, help and the default that right-click resets to. Use this for every plain setting;
// draw a custom control only when a picture says more (curves, wheels, diagrams), and give that
// control the same help, link and right-click behaviour.
import type {
  AmountSpec,
  ChoiceSpec,
  FlagSpec,
  SettingSpec,
} from "../settings/spec";
import { Slider, Toggle } from "../components/controls";
import { Block } from "./Card";
import { Choice, type ChoiceItem } from "./Choice";
import { Icon, isIconName } from "../effects/icons";
import type { ReactNode } from "react";

/** A row with its icon in front (effects/icons.tsx), as an effect's settings have. Without a
 * known icon the row is drawn as it is. Use it for a Slider or NumberField drawn by hand, so it
 * lines up with the Setting rows around it. */
export function IconRow({
  icon,
  children,
}: {
  icon?: string;
  children: ReactNode;
}) {
  if (!isIconName(icon)) return <>{children}</>;
  return (
    <div className="fx-param">
      <Icon name={icon} />
      <div className="fx-param-control">{children}</div>
    </div>
  );
}

/** `bare`: the setting sits alone under a heading of the same name, so it shows no label of its own. */
type Common = {
  label?: string;
  link?: string;
  lockKey?: string;
  bare?: boolean;
};

export function Setting(
  props: Common & {
    spec: AmountSpec;
    value: number;
    onChange: (v: number, gesture?: string) => void;
    onDrag?: (v: number | null) => void;
  },
): JSX.Element;
export function Setting<T extends string | number>(
  props: Common & {
    spec: ChoiceSpec<T>;
    value: T;
    onChange: (v: T) => void;
    options?: readonly ChoiceItem<T>[];
    columns?: number;
  },
): JSX.Element;
export function Setting(
  props: Common & {
    spec: FlagSpec;
    value: boolean;
    onChange: (v: boolean) => void;
  },
): JSX.Element;
export function Setting(
  props: Common & {
    spec: SettingSpec;
    value: unknown;
    onChange: (v: never, gesture?: string) => void;
    options?: readonly ChoiceItem<string | number>[];
    columns?: number;
    onDrag?: (v: number | null) => void;
  },
) {
  const { spec, link, lockKey } = props;
  const label = props.label ?? spec.label;
  const onChange = props.onChange as (v: unknown, gesture?: string) => void;
  if (spec.kind === "amount") {
    const slider = (
      <Slider
        label={label}
        value={props.value as number}
        min={spec.min}
        max={spec.max}
        log={spec.log}
        step={spec.step}
        digits={spec.digits}
        suffix={spec.suffix}
        displayScale={spec.displayScale}
        commitOnRelease={spec.rebuilds}
        restarts={spec.rebuilds}
        resetTo={spec.default}
        lockKey={lockKey}
        help={spec.help}
        link={link}
        strip={spec.strip}
        onChange={(v, g) => onChange(v, g)}
        onDrag={props.onDrag}
      />
    );
    // the same icon row as an effect's settings
    return <IconRow icon={spec.icon}>{slider}</IconRow>;
  }
  if (spec.kind === "flag")
    return (
      <IconRow icon={spec.icon}>
        <Toggle
          label={label}
          checked={props.value as boolean}
          resetTo={spec.default}
          help={spec.help}
          restarts={spec.rebuilds}
          onChange={(v) => onChange(v)}
        />
      </IconRow>
    );
  // an option's glyph is drawn as its icon
  const options = (props.options ?? spec.options).map(
    (o: ChoiceItem<string | number>) =>
      o.icon === undefined && isIconName(o.glyph)
        ? { ...o, icon: <Icon name={o.glyph} size={14} /> }
        : o,
  );
  return (
    <IconRow icon={spec.icon}>
      <Block label={label} help={spec.help} bare={props.bare}>
        <Choice
          options={options}
          value={props.value as string | number}
          look={spec.look}
          columns={props.columns}
          label={label}
          help={spec.help}
          restarts={spec.rebuilds}
          onPick={(v) => v !== props.value && onChange(v)}
          onReset={() => spec.default !== props.value && onChange(spec.default)}
        />
      </Block>
    </IconRow>
  );
}
