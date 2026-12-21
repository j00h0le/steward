import type { Metadata } from "next";
import Link from "next/link";
import "./globals.css";

export const metadata: Metadata = {
  title: "Steward: a guarded customer service agent",
  description: "The model proposes; code and humans countersign.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>
        <header className="top">
          <Link href="/" className="brand">
            Steward
          </Link>
          <span className="tagline">The model proposes; code and humans countersign.</span>
          <nav>
            <Link href="/">Customer chat</Link>
            <Link href="/operator">Operator console</Link>
          </nav>
        </header>
        <main>{children}</main>
      </body>
    </html>
  );
}
