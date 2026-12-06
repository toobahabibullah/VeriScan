export interface LabelTheme {
  display: string;
  accentText: string;
  badge: string;
  bar: string;
  card: string;
  glow: string;
}

const FALLBACK: LabelTheme = {
  display: "Uncertain",
  accentText: "text-slate-200",
  badge: "border-slate-400/30 bg-slate-400/10 text-slate-200",
  bar: "bg-slate-400",
  card: "border-white/10 bg-white/[0.03]",
  glow: "",
};

export const LABEL_THEMES: Record<string, LabelTheme> = {
  real: {
    display: "Real",
    accentText: "text-emerald-300",
    badge: "border-emerald-400/30 bg-emerald-400/10 text-emerald-200",
    bar: "bg-emerald-400",
    card: "border-emerald-400/25 bg-emerald-400/[0.05]",
    glow: "shadow-[0_0_80px_-30px_rgba(52,211,153,0.55)]",
  },
  authentic: {
    display: "Authentic",
    accentText: "text-emerald-300",
    badge: "border-emerald-400/30 bg-emerald-400/10 text-emerald-200",
    bar: "bg-emerald-400",
    card: "border-emerald-400/25 bg-emerald-400/[0.05]",
    glow: "shadow-[0_0_80px_-30px_rgba(52,211,153,0.55)]",
  },
  ai_generated: {
    display: "AI-generated",
    accentText: "text-violet-300",
    badge: "border-violet-400/30 bg-violet-400/10 text-violet-200",
    bar: "bg-violet-400",
    card: "border-violet-400/25 bg-violet-400/[0.05]",
    glow: "shadow-[0_0_80px_-30px_rgba(167,139,250,0.55)]",
  },
  manipulated: {
    display: "Manipulated",
    accentText: "text-amber-300",
    badge: "border-amber-400/30 bg-amber-400/10 text-amber-200",
    bar: "bg-amber-400",
    card: "border-amber-400/25 bg-amber-400/[0.05]",
    glow: "shadow-[0_0_80px_-30px_rgba(251,191,36,0.5)]",
  },
  uncertain: {
    display: "Uncertain",
    accentText: "text-amber-200",
    badge: "border-amber-400/30 bg-amber-400/10 text-amber-200",
    bar: "bg-amber-400",
    card: "border-amber-400/25 bg-amber-400/[0.05]",
    glow: "",
  },
};

export function labelTheme(label: string): LabelTheme {
  return LABEL_THEMES[label] ?? FALLBACK;
}

export function displayLabel(label: string): string {
  return labelTheme(label).display;
}
