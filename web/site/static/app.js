"use strict";

const $ = (id) => document.getElementById(id);
const MODELS = { google: "gemini-3.1-flash-lite", openai: "gpt-4o-mini", anthropic: "claude-haiku-5-5" };
const STATES = {
  waking: "Réveil du calcul sur Hugging Face. Cela peut prendre quelques minutes.",
  queued: "Une autre analyse est en cours, la tienne attend son tour.",
  running: "Analyse en cours. Compte une dizaine de minutes pour une variance. Garde cet onglet ouvert.",
};
let csv = null;
let runId = null;
let siteKey = false;

async function api(path, body) {
  const options = body && {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  };
  const response = await fetch(path, options);
  const data = await response.json().catch(() => ({ error: "Le site ne répond pas." }));
  if (response.status === 401 && path !== "/api/login") show(false);
  if (!response.ok) throw Object.assign(new Error(data.error), { answered: true });
  return data;
}

// ---------------------------------------------------------------- password

function show(open) {
  $("site").hidden = !open;
  $("login").hidden = open;
  if (!open) $("password").focus();
}

async function enter() {
  try {
    siteKey = (await api("/api/settings")).site_key;
  } catch {
    return show(false);
  }
  $("site-key").hidden = !siteKey;
  $("llm").open = !siteKey;
  show(true);
}

$("login-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  $("login-error").textContent = "";
  try {
    await api("/api/login", { password: $("password").value });
    $("password").value = "";
    await enter();
  } catch (error) {
    $("login-error").textContent = error.message;
  }
});

$("logout").addEventListener("click", async () => {
  await api("/api/logout", {});
  location.reload();
});

// ---------------------------------------------------------------- file

function splitHeader(text) {
  const header = text.replace(/^\uFEFF/, "").trimStart().split(/\r?\n/)[0];
  const separator = [";", "\t", "|", ","].find((s) => header.includes(s)) || ",";
  return header.split(separator).map((c) => c.trim().replace(/^"|"$/g, ""));
}

function fill(select, columns, empty, chosen) {
  select.replaceChildren(new Option(empty, ""), ...columns.map((c) => new Option(c, c)));
  select.value = chosen || "";
}

async function load(file) {
  if (!file) return;
  if (file.size > 10e6) {
    $("error").textContent = "Le fichier dépasse 10 Mo.";
    return;
  }
  const bytes = await file.arrayBuffer();
  try {
    csv = new TextDecoder("utf-8", { fatal: true }).decode(bytes);
  } catch {
    csv = new TextDecoder("windows-1252").decode(bytes); // Excel in French
  }
  $("error").textContent = "";
  const columns = splitHeader(csv);
  $("file-name").textContent = file.name;
  $("file-info").textContent = `${columns.length} colonnes`;
  const named = (pattern) => columns.find((c) => pattern.test(c));
  fill($("col-ds"), columns, "Trouver seul", named(/^(ds|dates?|datetime|time|timestamp|ann[ée]e|year)$/i));
  fill($("col-y"), columns, "Trouver seul", named(/^y$/));
  fill($("col-uid"), columns, "Une seule série", named(/^unique_id$/));
  $("col-exog").replaceChildren(
    ...columns.map((c) => {
      const label = document.createElement("label");
      const box = Object.assign(document.createElement("input"), { type: "checkbox", value: c });
      label.className = "check";
      label.append(box, c);
      return label;
    }),
  );
  $("roles").hidden = $("file-remove").hidden = false;
}

$("file").addEventListener("change", () => load($("file").files[0]));
$("file-remove").addEventListener("click", () => {
  csv = null;
  $("file").value = "";
  $("file-name").textContent = "Choisis un fichier CSV";
  $("file-info").textContent = "ou dépose-le ici, 10 Mo au plus";
  $("roles").hidden = $("file-remove").hidden = true;
});
for (const type of ["dragover", "dragleave", "drop"]) {
  $("drop").addEventListener(type, (event) => {
    event.preventDefault();
    $("drop").classList.toggle("over", type === "dragover");
    if (type === "drop") load(event.dataTransfer.files[0]);
  });
}

// ---------------------------------------------------------------- form

const isPython = () => $("tab-python").getAttribute("aria-selected") === "true";
for (const name of ["question", "python"]) {
  $(`tab-${name}`).addEventListener("click", () => {
    for (const other of ["question", "python"]) {
      $(`tab-${other}`).setAttribute("aria-selected", other === name);
      $(`panel-${other}`).hidden = other !== name;
    }
  });
}
for (const button of document.querySelectorAll(".examples button")) {
  button.addEventListener("click", () => ($("line").value = button.textContent));
}
$("provider").addEventListener("change", () => ($("model").value = MODELS[$("provider").value]));
$("model").value = MODELS.google;

const checked = (id) => [...$(id).querySelectorAll("input:checked")].map((box) => box.value);

function request() {
  const common = {
    csv,
    columns: csv && {
      ds: $("col-ds").value,
      y: $("col-y").value,
      unique_id: $("col-uid").value,
      exog: checked("col-exog"),
    },
    provider: $("provider").value,
    model: $("model").value.trim(),
    api_key: $("key").value.trim(),
    gpu_models: checked("gpu"),
  };
  if (isPython()) {
    const line = $("line").value.trim();
    if (!line) throw new Error("Écris un appel à TimeCopilot.");
    if (!line.includes("tc.estimate")) needKey(common);
    return { ...common, line };
  }
  const question = $("question").value.trim();
  if (!question) throw new Error("Écris ta question.");
  needKey(common);
  return {
    ...common,
    question,
    target: $("target").value,
    freq: $("freq").value,
    h: Number($("h").value) || null,
  };
}

function needKey(common) {
  if (common.api_key || siteKey) return;
  $("llm").open = true;
  $("key").focus();
  throw new Error("Il faut une clé Gemini, OpenAI ou Anthropic.");
}

async function follow(job, onState) {
  let failures = 0;
  for (;;) {
    await new Promise((done) => setTimeout(done, 2000));
    let state;
    try {
      state = await api(`/api/jobs/${job}`);
      failures = 0;
    } catch (error) {
      // a short network cut does not lose the analysis; an answer does
      if (error.answered || ++failures > 10) throw error;
      continue;
    }
    if (state.state === "done") {
      if (state.result.error) throw new Error(state.result.error);
      return state.result;
    }
    onState(state);
  }
}

const clock = (s) => (s < 60 ? `${s} s` : `${Math.floor(s / 60)} min ${s % 60} s`);

$("form").addEventListener("submit", async (event) => {
  event.preventDefault();
  $("error").textContent = "";
  let body;
  try {
    body = request();
  } catch (error) {
    $("error").textContent = error.message;
    return;
  }
  $("go").disabled = true;
  $("empty").hidden = $("result").hidden = true;
  $("wait-text").textContent = STATES.waking;
  $("wait-time").textContent = "";
  $("wait").hidden = false;
  if (innerWidth <= 900) $("output").scrollIntoView();
  try {
    const { job } = await api("/api/run", body);
    display(
      await follow(job, ({ state, seconds }) => {
        if ($("wait-text").textContent !== STATES[state]) $("wait-text").textContent = STATES[state];
        $("wait-time").textContent = clock(seconds);
      }),
    );
  } catch (error) {
    $("error").textContent = error.message;
    $("empty").hidden = false;
  }
  $("wait").hidden = true;
  $("go").disabled = false;
});

// ---------------------------------------------------------------- result

function display(result) {
  runId = result.run_id;
  $("data-note").textContent = `${result.data_note} Calcul : ${clock(result.seconds)}.`;
  $("answer").innerHTML = result.answer_html || ""; // escaped by the server
  $("answer").hidden = !result.answer_html;
  $("figure").src = `data:image/png;base64,${result.figure}`;
  $("report").innerHTML = result.report_html;
  $("code").textContent = result.code;
  $("downloads").replaceChildren(
    ...Object.entries(result.tables).map(([name, text]) =>
      Object.assign(document.createElement("a"), {
        href: URL.createObjectURL(new Blob([text], { type: "text/csv" })),
        download: name,
        textContent: `Télécharger ${name}`,
      }),
    ),
  );
  $("chat").replaceChildren();
  $("ask").hidden = !runId;
  $("result").hidden = false;
}

$("copy").addEventListener("click", async () => {
  await navigator.clipboard.writeText($("code").textContent);
  $("copy").textContent = "Copié";
  setTimeout(() => ($("copy").textContent = "Copier"), 1500);
});

$("ask").addEventListener("submit", async (event) => {
  event.preventDefault();
  const question = $("follow").value.trim();
  if (!question) return;
  const button = event.target.querySelector("button");
  const asked = Object.assign(document.createElement("p"), { className: "asked", textContent: question });
  const answer = Object.assign(document.createElement("div"), { className: "prose", textContent: "Réponse en cours…" });
  $("chat").append(asked, answer);
  $("follow").value = "";
  button.disabled = true;
  try {
    const { job } = await api("/api/ask", { run_id: runId, question, api_key: $("key").value.trim() });
    answer.innerHTML = (await follow(job, () => {})).answer_html;
  } catch (error) {
    answer.className = "error";
    answer.textContent = error.message;
  }
  button.disabled = false;
});

enter();
