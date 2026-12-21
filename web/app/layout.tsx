import type { Metadata } from "next";
import { Schibsted_Grotesk } from "next/font/google";
import Link from "next/link";
import "./globals.css";

// Same typeface and ink-on-paper look as jooholee.dev, where this demo is linked from.
const grotesk = Schibsted_Grotesk({ subsets: ["latin"], variable: "--font-grotesk" });

export const metadata: Metadata = {
  title: "Steward: an AI agent that can't act alone",
  description: "A customer service agent whose every change is signed off by rules, the customer and an operator.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className={grotesk.variable}>
      <body>
        <header className="mx-auto flex h-16 max-w-7xl items-center justify-between px-5 sm:px-8">
          <Link href="/" className="text-lg font-medium tracking-tight">
            Steward
          </Link>
          <nav className="flex flex-wrap justify-end gap-x-6 gap-y-1 text-sm">
            <Link href="/" className="underline-offset-4 hover:underline">
              Customer chat
            </Link>
            <Link href="/operator" className="underline-offset-4 hover:underline">
              Operator console
            </Link>
            <Link href="/break" className="underline-offset-4 hover:underline">
              Try to break it
            </Link>
            <Link href="/results" className="underline-offset-4 hover:underline">
              Results
            </Link>
            <Link href="/discovery" className="underline-offset-4 hover:underline">
              Discovery
            </Link>
          </nav>
        </header>
        <main>{children}</main>
      </body>
    </html>
  );
}
