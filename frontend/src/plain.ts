/**
 * Plain-English helpers for the UI.
 *
 * The interface never shows raw measurements, scores, percentages, dataset
 * column names or backend jargon. Everything user-facing is translated to
 * everyday words here, in one place.
 */

const FEATURE_PLAIN: Record<string, string> = {
  locPctJitter: "jitter",
  locAbsJitter: "jitter",
  rapJitter: "jitter",
  ppq5Jitter: "jitter",
  ddpJitter: "jitter",
  locShimmer: "shimmer",
  locDbShimmer: "shimmer",
  apq3Shimmer: "shimmer",
  apq5Shimmer: "shimmer",
  apq11Shimmer: "shimmer",
  ddaShimmer: "shimmer",
  meanAutoCorrHarmonicity: "harmonicity",
  meanNoiseToHarmHarmonicity: "noise in the voice",
  meanHarmToNoiseHarmonicity: "harmonicity",
  RPDE: "voice complexity",
  DFA: "voice steadiness",
  PPE: "pitch irregularity",
  minIntensity: "loudness control",
  maxIntensity: "loudness control",
  meanIntensity: "loudness control",
  "MDVP:Fo(Hz)": "pitch",
  "MDVP:Fhi(Hz)": "highest pitch",
  "MDVP:Flo(Hz)": "lowest pitch",
  "MDVP:Jitter(%)": "jitter",
  "MDVP:Jitter(Abs)": "jitter",
  "MDVP:RAP": "jitter",
  "MDVP:PPQ": "jitter",
  "Jitter:DDP": "jitter",
  "MDVP:Shimmer": "shimmer",
  "MDVP:Shimmer(dB)": "shimmer",
  "Shimmer:APQ3": "shimmer",
  "Shimmer:APQ5": "shimmer",
  "MDVP:APQ": "shimmer",
  "Shimmer:DDA": "shimmer",
  NHR: "noise in the voice",
  HNR: "harmonicity",
  spread1: "pitch variation",
  spread2: "pitch variation",
  D2: "voice variation",
};

/** "locPctJitter" -> "jitter"; unknown codes become readable words. */
export function humanizeFeature(name: string): string {
  const mapped = FEATURE_PLAIN[name];
  if (mapped) return mapped;
  return name
    .replace(/^(MDVP|Shimmer|Jitter):/i, "")
    .replace(/([a-z0-9])([A-Z])/g, "$1 $2")
    .replace(/[^A-Za-z ]/g, " ")
    .trim()
    .toLowerCase();
}

/** Confidence in the chosen answer, in words (0..1). */
export function confidenceWords(confidence: number | null | undefined): string {
  if (confidence == null || Number.isNaN(confidence)) return "not sure yet";
  if (confidence >= 0.8) return "fairly confident";
  if (confidence >= 0.65) return "moderately confident";
  if (confidence >= 0.5) return "a little confident";
  return "not very confident";
}

/** How sure the leaning is, from a Parkinson's-leaning percentage (0..100). */
export function certaintyWords(pdPercent: number | null | undefined): string {
  if (pdPercent == null || Number.isNaN(pdPercent)) return "No run yet";
  const distance = Math.abs(pdPercent - 50);
  if (distance >= 30) return "Fairly sure";
  if (distance >= 15) return "Moderately sure";
  return "A little sure";
}

/** Knowledge-source id -> friendly library name. */
export function sourceLabel(sourceId: string): string {
  const file = sourceId.split("#")[0] ?? sourceId;
  if (file.includes("voice_biomarkers")) return "Voice biomarkers guide";
  if (file.includes("system_architecture")) return "How the system works";
  if (file.startsWith("knowledge/")) return "Project library";
  if (file.startsWith("training/")) return "Past case summary";
  return "Project library";
}

const JARGON_PLAIN: Array<[RegExp, string]> = [
  [/\bcosine similarity\b/gi, "closeness"],
  [/\btf-idf\b/gi, "text matching"],
  [/\bfeasibility score\b/gi, "fit"],
  [/\bfeasibility\b/gi, "fit"],
  [/\bthreshold\b/gi, "cut-off point"],
  [/\bprobabilities\b/gi, "likelihoods"],
  [/\bprobability\b/gi, "likelihood"],
  [/\bcosine\b/gi, "closeness"],
  [/\btokens\b/gi, "words"],
  [/\btoken\b/gi, "word"],
];

/**
 * Scrub backend trace/log text for display: strip measurements, scores,
 * code names and file paths, humanize feature codes, keep the sentence.
 */
export function toPlainWords(text: string | null | undefined): string {
  if (!text) return "";
  let out = String(text);
  out = out.replace(/`([^`]*)`/g, (_m, inner: string) =>
    /\d/.test(inner) ? " " : inner.replace(/_/g, " "),
  );
  out = out.replace(/\b(?:knowledge|backend|docs)\/[^\s)]+/g, "the library");
  for (const [raw, plain] of Object.entries(FEATURE_PLAIN)) {
    out = out.split(raw).join(plain);
  }
  out = out.replace(/\b[A-Za-z][A-Za-z0-9]*:[A-Za-z][^\s]*/g, " ");
  out = out.replace(/\b[A-Za-z][A-Za-z0-9_]*=[^\s,;]+/g, " ");
  out = out.replace(/([A-Za-z]+(?:_[A-Za-z]+)+)/g, (_m, p1: string) =>
    p1.replace(/_/g, " "),
  );
  for (const [pattern, plain] of JARGON_PLAIN) {
    out = out.replace(pattern, plain);
  }
  out = out.replace(
    /\b\d[\d,]*(?:\.\d+)?(?:\s*(?:\.\.|-|–|—|to)\s*\d[\d,]*(?:\.\d+)?)?\s*%?/g,
    " ",
  );
  out = out.replace(/\b\.\d+\b/g, " ");
  out = out.replace(/\bPD\b/g, "Parkinson's");
  out = out.replace(/\bHEALTHY\b/g, "healthy");
  out = out.replace(/\s*->\s*/g, " to ");
  out = out.replace(/[ \t]{2,}/g, " ");
  out = out.replace(/\s+([.,!?;:])/g, "$1");
  out = out.replace(/(^|\n)\s*[.,;:]\s*/g, "$1");
  out = out.replace(/\s+-\s+/g, " ");
  out = out.replace(/\(\s*\)/g, "");
  out = out.replace(/\(s\)/g, "s");
  // Collapse mechanical repeats from code-name mapping ("jitter, jitter, jitter").
  out = out.replace(/\b(\w+)(?:\s*,\s*\1\b)+/gi, "$1");
  out = out.replace(/\b(\w+)(?:\s+\1\b)+/gi, "$1");
  return out.trim();
}
