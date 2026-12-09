import React from "react";
import { Composition } from "remotion";
import { HookCard, HookCardProps } from "./compositions/HookCard";
import { ReactionBadge, ReactionBadgeProps } from "./compositions/ReactionBadge";
import { ProgressBar, ProgressBarProps } from "./compositions/ProgressBar";

const defaultHookProps: HookCardProps = {
  hook: "Wait Until You See This Reaction",
  accentColor: "#FFD700",
  outWidth: 720,
  outHeight: 1280,
};

const defaultBadgeProps: ReactionBadgeProps = {
  label: "WAIT WHAT?!",
  kind: "shock_burst",
  outWidth: 720,
  outHeight: 1280,
};

const defaultProgressProps: ProgressBarProps = {
  color: "#FFD700",
  height: 6,
  ticks: [0.35, 0.72],
  outWidth: 720,
  outHeight: 1280,
};

export const RemotionRoot: React.FC = () => {
  return (
    <>
      <Composition
        id="HookCard"
        component={HookCard}
        durationInFrames={90}
        fps={30}
        width={720}
        height={1280}
        defaultProps={defaultHookProps}
        calculateMetadata={({ props }) => ({
          width: props.outWidth || 720,
          height: props.outHeight || 1280,
        })}
      />
      <Composition
        id="ReactionBadge"
        component={ReactionBadge}
        durationInFrames={36}
        fps={30}
        width={720}
        height={1280}
        defaultProps={defaultBadgeProps}
        calculateMetadata={({ props }) => ({
          width: props.outWidth || 720,
          height: props.outHeight || 1280,
        })}
      />
      <Composition
        id="ProgressBar"
        component={ProgressBar}
        durationInFrames={300}
        fps={30}
        width={720}
        height={1280}
        defaultProps={defaultProgressProps}
        calculateMetadata={({ props }) => ({
          width: props.outWidth || 720,
          height: props.outHeight || 1280,
        })}
      />
    </>
  );
};
