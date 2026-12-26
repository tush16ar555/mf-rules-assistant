// The browser versions of search.py and answer.py. tests/test_site.mjs checks that they agree.

export const NOT_FOUND = "I could not find this in the rules I have.";
const REFUSAL = /i could not find this in the rules|(sources|rules) (provided )?do(es)? not (contain|mention|provide|include|specify)/i;
export const queryPrompt = (question) => `task: search result | query: ${question}`;

// vectors: Int8Array, one row of `size` values per chunk, each row scaled to length 1 and then by 127
export function closest(query, vectors, size, top = 5) {
  const scores = [];
  for (let row = 0; row * size < vectors.length; row++) {
    let dot = 0;
    for (let i = 0; i < size; i++) dot += query[i] * vectors[row * size + i];
    scores.push([dot, row]);
  }
  return scores.sort((a, b) => b[0] - a[0]).slice(0, top).map(([dot, row]) => ({ row, score: dot / 127 }));
}

export function buildMessages(question, sources, system) {
  const blocks = sources.map((s, i) => `[${i + 1}] ${s.document}, ${s.label}: ${s.heading}\n${s.text}`);
  return [
    { role: "system", content: system },
    { role: "user", content: `Sources:\n\n${blocks.join("\n\n")}\n\nQuestion: ${question}` },
  ];
}

const UNITS = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen " +
  "sixteen seventeen eighteen nineteen").split(" ");
const TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split(" ");
const WORDS = new Map([...UNITS.map((w, n) => [w, n]), ...TENS.map((w, n) => [w, 20 + 10 * n])]);

export function numbersIn(text) {
  const found = new Set();
  for (const [n] of text.matchAll(/\d[\d,]*(?:\.\d+)?/g)) found.add(Number(n.replaceAll(",", "")));
  const lower = text.toLowerCase();
  const pair = new RegExp(`\\b(${TENS.join("|")})[- ](${UNITS.slice(1, 10).join("|")})\\b`, "g");
  for (const [, ten, unit] of lower.matchAll(pair)) found.add(WORDS.get(ten) + WORDS.get(unit));
  for (const [word] of lower.replace(pair, " ").matchAll(/[a-z]+/g)) if (WORDS.has(word)) found.add(WORDS.get(word));
  return found;
}

export function check(text, sources) {
  const refused = REFUSAL.test(text);
  const cited = [];
  for (const [, group] of text.matchAll(/\[(\d+(?:\s*,\s*\d+)*)\]/g))
    for (const n of group.split(",").map(Number)) if (!cited.includes(n)) cited.push(n);
  const valid = cited.filter((n) => n >= 1 && n <= sources.length);
  const support = numbersIn(valid.map((n) => sources[n - 1]).map((s) => `${s.document} ${s.label} ${s.heading} ${s.text}`).join(" "));
  const stated = numbersIn(text.replace(/\[[\d,\s]+\]/g, " "));
  return {
    refused,
    cited: valid,
    invalid: cited.filter((n) => !valid.includes(n)),
    unsupported: refused ? [] : [...stated].filter((n) => n !== 1 && !support.has(n)).sort((a, b) => a - b),
  };
}
