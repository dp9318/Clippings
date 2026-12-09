import React from "react";
import { AbsoluteFill, useCurrentFrame, useVideoConfig } from "remotion";

export interface ProgressBarProps {
  color: string;
  height: number;
  ticks: number[];
  outWidth: number;
  outHeight: number;
}

export const ProgressBar: React.FC<ProgressBarProps> = ({
  color = "#FFD700",
  height = 6,
  ticks = [],
}) => {
  const frame = useCurrentFrame();
  const { durationInFrames } = useVideoConfig();
  const pct = Math.min(100, Math.max(0, (frame / Math.max(1, durationInFrames - 1)) * 100));

  return (
    <AbsoluteFill
      style={{
        backgroundColor: "transparent",
        justifyContent: "flex-end",
      }}
    >
      <div style={{ position: "relative", width: "100%", height, backgroundColor: "rgba(255,255,255,0.16)" }}>
        <div
          style={{
            width: `${pct.toFixed(2)}%`,
            height: "100%",
            backgroundColor: color,
          }}
        />
        {ticks.map((t, idx) => (
          <div
            key={idx}
            style={{
              position: "absolute",
              left: `${Math.min(99, Math.max(1, t * 100)).toFixed(2)}%`,
              top: 0,
              width: 3,
              height: "100%",
              backgroundColor: "rgba(15, 18, 25, 0.75)",
            }}
          />
        ))}
      </div>
    </AbsoluteFill>
  );
};
