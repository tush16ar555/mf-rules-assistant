import { Wllama } from "./vendor/wllama.js";
import { NOT_FOUND, buildMessages, check, closest, queryPrompt } from "./rules.js";

const SEARCH_MODEL = "https://huggingface.co/ggml-org/embeddinggemma-300m-qat-q8_0-GGUF/resolve/main/embeddinggemma-300m-qat-Q8_0.gguf";
const ANSWER_MODEL = "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/Qwen3.5-2B-Q4_K_M.gguf";
const EXAMPLES = ["q42", "q46", "q62", "q71", "q82", "q91"];

const $ = (id) => document.getElementById(id);
const json = (path) => fetch(path).then((r) => (r.ok ? r.json() : Promise.reject(new Error(`${path}: ${r.status}`))));
const element = (tag, text = "", className = "") => Object.assign(document.createElement(tag), { textContent: text, className });

let rules, vectors, current;
const models = {};
const ready = Promise.all([
  json("data/rules.json").then((data) => (rules = data)),
  fetch("data/vectors.bin").then((r) => r.arrayBuffer()).then((data) => (vectors = new Int8Array(data))),
]);

function status(text, percent) {
  $("status").hidden = !text;
  $("status-text").textContent = text;
  $("progress").hidden = percent === undefined;
  if (percent !== undefined) $("progress").value = percent;
}

function model(name, url, options) {
  models[name] ??= (async () => {
    const wllama = new Wllama({ default: new URL("vendor/wllama.wasm", document.baseURI).href });
    await wllama.loadModelFromUrl(url, {
      ...options,
      progressCallback: ({ loaded, total }) =>
        status(`Downloading the ${name} model, once only: ${Math.round(loaded / 1e6)} of ${Math.round(total / 1e6)} MB`, (100 * loaded) / total),
    });
    return wllama;
  })().catch((error) => {
    delete models[name]; // so that asking again tries again
    throw error;
  });
  return models[name];
}

function showSources(sources, cited = []) {
  $("sources").replaceChildren(...sources.map((s, i) => {
    const details = element("details");
    details.open = cited.length ? cited.includes(i + 1) : i === 0;
    const summary = element("summary");
    summary.append(element("span", `[${i + 1}] ${s.document}, ${s.label}`, "where"));
    if (cited.includes(i + 1)) summary.append(element("span", " · used in the answer", "used"));
    summary.append(element("span", s.heading, "topic"));
    const link = element("a", `Open page ${s.page} of the SEBI PDF`);
    Object.assign(link, { href: s.url, target: "_blank", rel: "noopener" });
    details.append(summary, element("blockquote", s.text), link);
    const item = element("li");
    item.append(details);
    return item;
  }));
}

function showAnswer(text, sources) {
  const result = check(text, sources);
  $("answer").textContent = text;
  const [verdict, tone] = result.refused
    ? ["Nothing in these two documents answers this, so no answer is given. The nearest clauses are below.", ""]
    : result.invalid.length || !result.cited.length
      ? ["Check this one yourself: the answer does not name a valid source.", "bad"]
      : result.unsupported.length
        ? [`Check this one yourself: ${result.unsupported.join(", ")} does not appear in the cited clauses.`, "bad"]
        : ["Sources named, and every number in the answer appears in them.", "good"];
  $("verdict").textContent = verdict;
  $("verdict").className = tone;
  showSources(sources, result.cited);
}

function open(question, sources) {
  current = { question, sources };
  $("asked").textContent = question;
  $("answer").textContent = $("verdict").textContent = "";
  $("write").hidden = $("write-note").hidden = true;
  $("result").hidden = false;
  showSources(sources);
}

async function find(question) {
  await ready;
  status("Starting the search model…");
  const search = await model("search", SEARCH_MODEL, { embeddings: true, n_ctx: 2048, n_batch: 2048, n_ubatch: 2048 });
  status("Searching…");
  const reply = await search.createEmbedding({ input: queryPrompt(question) });
  const hits = closest(reply.data[0].embedding, vectors, rules.size);
  open(question, hits.map(({ row }) => rules.chunks[row]));
  if (hits[0].score < rules.minScore) return showAnswer(NOT_FOUND, current.sources);
  $("write").hidden = $("write-note").hidden = false;
  $("write-note").textContent = models.answer
    ? "" : "Downloads a 1.3 GB language model the first time. " + (navigator.gpu
      ? "Best on a laptop or desktop." : "This browser has no GPU access, so an answer can take a few minutes.");
}

async function write() {
  const { question, sources } = current;
  status("Starting the answer model…");
  const writer = await model("answer", ANSWER_MODEL, { n_ctx: 6144 });
  status("Reading the clauses…");
  let text = "";
  const shown = () => text.replace(/<think>[\s\S]*?(<\/think>|$)/, "").trim();
  await writer.createChatCompletion({
    messages: buildMessages(question, sources, rules.system),
    max_tokens: 220, temperature: 0, stream: true,
    chat_template_kwargs: { enable_thinking: false }, // as in the test; otherwise the model spends its tokens on reasoning
    onData: (chunk) => {
      text += chunk.choices[0]?.delta?.content ?? "";
      if (shown()) status("Writing…");
      if (current.question === question) $("answer").textContent = shown();
    },
  });
  if (current.question !== question) return;
  $("write").hidden = $("write-note").hidden = true;
  showAnswer(shown(), sources);
}

async function run(task) {
  const buttons = document.querySelectorAll("button");
  buttons.forEach((b) => (b.disabled = true));
  try {
    await task();
    status("");
  } catch (error) {
    console.error(error);
    status("That did not work. Private windows often lack the storage it needs. Otherwise check your connection and free memory, then try again. The tested questions above work without any download.");
  } finally {
    buttons.forEach((b) => (b.disabled = false));
  }
}

const percent = (x) => `${Math.round(100 * x)}%`;

function table(caption, head, rows) {
  const box = element("div", "", "wide");
  const t = element("table");
  t.append(element("caption", caption));
  const line = (cells, first, rest) => {
    const tr = element("tr");
    cells.forEach((c, i) => tr.append(element(i ? rest : first, c, i ? "number" : "")));
    return tr;
  };
  const thead = element("thead"), tbody = element("tbody");
  thead.append(line(head, "th", "th"));
  tbody.append(...rows.map((r) => line(r, "th", "td")));
  t.append(thead, tbody);
  box.append(t);
  return box;
}

function showScores({ search_test: search, answers_test: answers, no_search_test: memory }) {
  const s = answers.summary, m = search.summary;
  const right = Math.round(s.facts_right_and_right_clause_cited * s.answerable_questions);
  const refused = Math.round(s.outside_questions_refused * s.outside_questions);
  $("scores").append(
    element("p", `On ${s.answerable_questions} test questions the rules do answer, it gave the right facts and cited the right clause for ${right}. ` +
      `On ${s.outside_questions} questions the rules do not answer, it correctly declined ${refused}. ` +
      "These questions were kept apart and not used to choose any setting. The marking is automatic: it looks for the key fact and the clause. " +
      "Read one by one, two of the answers marked right also add a wrong detail, about brokerage and about the total expense ratio."),
    table("Answers with the right facts", ["Same language model", "Right"], [
      ["Given the clauses found by the search", percent(s.facts_right)],
      ["From memory, with no search", percent(memory.summary.facts_right)],
    ]),
    table("Where the right clause came in the search results", ["Search", "First", "Top 5"], [
      ["By meaning (embeddings), used here", percent(m.semantic.right_clause_first), percent(m.semantic.right_clause_in_top_5)],
      ["By words (BM25)", percent(m.keyword.right_clause_first), percent(m.keyword.right_clause_in_top_5)],
      ["Both, merged", percent(m.hybrid.right_clause_first), percent(m.hybrid.right_clause_in_top_5)],
    ]),
  );
  const wrong = answers.rows.filter((r) => (r.kind === "answerable" ? !(r.facts_right && r.cites_right_clause) : !r.refused));
  if (wrong.length) {
    const list = element("details");
    list.append(element("summary", `The ${wrong.length} marked wrong`));
    for (const r of wrong) list.append(element("h4", r.question), element("p", r.answer));
    $("scores").append(list);
  }
}

function showExamples({ answers_test: answers }) {
  for (const row of answers.rows.filter((r) => EXAMPLES.includes(r.id))) {
    const button = element("button", row.question);
    button.type = "button";
    button.onclick = () => run(async () => {
      await ready;
      open(row.question, row.sources.map((id) => rules.chunks.find((c) => c.id === id)));
      showAnswer(row.answer, current.sources);
      $("result").scrollIntoView({ behavior: "smooth" });
    });
    const item = element("li");
    item.append(button);
    $("example-list").append(item);
  }
}

$("form").addEventListener("submit", (event) => {
  event.preventDefault();
  const question = $("question").value.trim();
  if (question) run(() => find(question));
});
$("write").addEventListener("click", () => run(write));
json("data/scores.json").then((scores) => { showScores(scores); showExamples(scores); }).catch((error) => {
  console.error(error);
  $("examples").hidden = true;
  $("scores").textContent = "The scores could not be loaded.";
});
