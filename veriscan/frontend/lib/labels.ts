export interface LabelTheme {
  display: string;
  accentText: string;
  bar: string;
}

const FALLBACK: LabelTheme = {
  display: "Uncertain",
  accentText: "label-uncertain",
  bar: "bar-uncertain",
};

export const LABEL_THEMES: Record<string, LabelTheme> = {
  real: {
    display: "Real",
    accentText: "label-real",
    bar: "bar-real",
  },
  authentic: {
    display: "Authentic",
    accentText: "label-authentic",
    bar: "bar-authentic",
  },
  ai_generated: {
    display: "AI-generated",
    accentText: "label-ai-generated",
    bar: "bar-ai-generated",
  },
  manipulated: {
    display: "Manipulated",
    accentText: "label-manipulated",
    bar: "bar-manipulated",
  },
  uncertain: FALLBACK,
};

export function labelTheme(label: string): LabelTheme {
  return LABEL_THEMES[label] ?? FALLBACK;
}

export function displayLabel(label: string): string {
  return labelTheme(label).display;
}
