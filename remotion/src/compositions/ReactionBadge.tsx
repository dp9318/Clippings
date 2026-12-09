import React from "react";
import { AbsoluteFill, interpolate, spring, useCurrentFrame, useVideoConfig } from "remotion";

export interface ReactionBadgeProps {
  label: string;
  kind: "shock_burst" | "loud_spike";
  outWidth: number;
  outHeight: number;
}

export const ReactionBadge: React.FC<ReactionBadgeProps> = ({
  label = "WAIT WHAT?!",
  kind = "loud_spike",
  outHeight = 1280,
}) => {
  const frame = useCurrentFrame();
  const { fps, durationInFrames } = useVideoConfig();

  const pop = spring({
    frame,
    fps,
    config: { damping: 10, stiffness: 260, mass: 0.55 },
  });
  const fadeOut = interpolate(
    frame,
    [Math.max(0, durationInFrames - 8), durationInFrames],
    [1, 0],
    { extrapolateLeft: "clamp", extrapolateRight: "clamp" }
  );

  const isShock = kind === "shock_burst";
  const bg = isShock ? "rgba(220, 38, 38, 0.92)" : "rgba(245, 158, 11, 0.94)";
  const fg = isShock ? "#FFFFFF" : "#0F1219";
  const fontSize = Math.max(18, Math.round(outHeight * 0.022));

  return (
    <AbsoluteFill
      style={{
        backgroundColor: "transparent",
        justifyContent: "flex-start",
        alignItems: "flex-start",
        paddingTop: Math.round(outHeight * 0.16),
        paddingLeft: 28,
      }}
    >
      <div
        style={{
          padding: "10px 20px",
          borderRadius: 999,
          backgroundColor: bg,
          border: "2px solid rgba(255,255,255,0.92)",
          boxShadow: "0 8px 20px rgba(0,0,0,0.4)",
          opacity: pop * fadeOut,
          transform: `scale(${interpolate(pop, [0, 1], [0.6, 1])}) rotate(-3deg)`,
        }}
      >
        <span
          style={{
            fontFamily: "Segoe UI, Arial, sans-serif",
            fontWeight: 900,
            fontSize,
            color: fg,
            letterSpacing: "0.03em",
          }}
        >
          {label}
        </span>
      </div>
    </AbsoluteFill>
  );
};
