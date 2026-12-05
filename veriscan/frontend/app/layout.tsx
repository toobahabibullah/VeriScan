import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "VeriScan AI — media forensics screening",
  description:
    "Research prototype that screens images for AI generation or manipulation cues using a self-trained CNN, Grad-CAM and metadata analysis. Outputs are probabilistic signals, not proof.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
