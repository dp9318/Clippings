import React from "react";
import { AbsoluteFill, interpolate, spring, useCurrentFrame, useVideoConfig } from "remotion";

export interface HookCardProps {
  hook: string;
  accentColor: string;
  outWidth: number;
  outHeight: number;
}

export const HookCard: React.FC<HookCardProps> = ({
  hook,
  accentColor = "#FFD700",
  outHeight = 1280,
}) => {
  const frame = useCurrentFrame();
  const { fps, durationInFrames } = useVideoConfig();

  const enter = spring({
    frame,
    fps,
    config: { damping: 14, stiffness: 180, mass: 0.7 },
  });
  const exit = interpolate(
    frame,
    [Math.max(0, durationInFrames - 10), durationInFrames],
    [1, 0],
    { extrapolateLeft: "clamp", extrapolateRight: "clamp" }
  );

  const scale = interpolate(enter, [0, 1], [0.88, 1]) * interpolate(exit, [0, 1], [0.94, 1]);
  const translateY = interpolate(enter, [0, 1], [-24, 0]);
  const fontSize = Math.max(22, Math.round(outHeight * 0.028));

  return (
    <AbsoluteFill
      style={{
        backgroundColor: "transparent",
        justifyContent: "flex-start",
        alignItems: "center",
        paddingTop: Math.round(outHeight * 0.05),
      }}
    >
      <div
        style={{
          maxWidth: "86%",
          padding: "14px 28px",
          borderRadius: 18,
          backgroundColor: "rgba(14, 16, 24, 0.88)",
          border: `3px solid ${accentColor}`,
          boxShadow: "0 10px 28px rgba(0, 0, 0, 0.45)",
          opacity: enter * exit,
          transform: `translateY(${translateY}px) scale(${scale})`,
          textAlign: "center",
        }}
      >
        <span
          style={{
            fontFamily: "Segoe UI, Arial, sans-serif",
            fontWeight: 800,
            fontSize,
            lineHeight: 1.2,
            color: "#FFFFFF",
            textShadow: "0 2px 6px rgba(0,0,0,0.65)",
          }}
        >
          {hook}
        </span>
      </div>
    </AbsoluteFill>
  );
};
