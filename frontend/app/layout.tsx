import type { Metadata } from "next";
import { Inter, JetBrains_Mono, Geist } from "next/font/google";
import "./globals.css";
import { cn } from "@/lib/utils";

const geist = Geist({subsets:['latin'],variable:'--font-sans'});

const inter = Inter({
  variable: "--font-inter",
  subsets: ["latin"],
});

const jetbrainsMono = JetBrains_Mono({
  variable: "--font-jetbrains-mono",
  subsets: ["latin"],
});

export const metadata: Metadata = {
  title: "DocMind — Editorial Research Workspace",
  description:
    "Grounded RAG document research workspace with Hybrid BM25 + FlashRank retrieval, multi-PDF scope filtering, and persistent SQLite memory.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html
      lang="en"
      className={cn("dark", "h-full", "antialiased", inter.variable, jetbrainsMono.variable, "font-sans", geist.variable)}
    >
      <body className="min-h-full bg-[#0B1120] text-[#F1F5F9] font-sans selection:bg-[#002E6A] selection:text-[#D8E2FF]">
        {children}
      </body>
    </html>
  );
}
