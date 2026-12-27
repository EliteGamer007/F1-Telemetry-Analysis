import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  metadataBase: new URL('https://f1-telemetry-sooty.vercel.app'),
  title: 'F1 Telemetry Analysis | Race replay and pit strategy',
  description: 'Replay the 2026 Miami Grand Prix, compare driver traces and test your pit calls against four simulated teams across 24 circuits.',
  openGraph: { type: 'website', siteName: 'F1 Telemetry Analysis' },
  twitter: { card: 'summary_large_image' },
  icons: { icon: '/timing.svg' },
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className="dark">
      <body className="antialiased">{children}</body>
    </html>
  );
}
