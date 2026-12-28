// Stands in for Twilio Conversation Relay: speech to text, text to speech, and the same WebSocket messages.
"use strict";

const $ = (id) => document.getElementById(id);
const LANG = new URLSearchParams(location.search).get("lang") || "en-US";

const UNSUPPORTED_TYPES = ["play", "sendDigits", "config", "language", "hints"];
const UNSUPPORTED_TEXT_FIELDS = ["interruptible", "preemptible", "lang"];
const MIC_ERRORS = {
  "not-allowed": "The microphone is blocked. Allow it in Chrome's site settings and start a new call.",
  "service-not-allowed": "Chrome does not allow speech recognition here.",
  "audio-capture": "No microphone was found.",
  "language-not-supported": `Speech recognition does not support ${LANG}.`,
};

// The call in progress, or null. Every callback checks that its own call is still this one.
let call = null;

// ---------- Page ----------

function addLine(parent, text) {
  const box = parent === $("lines") ? $("transcript") : parent;
  const line = document.createElement("div");
  line.textContent = text;
  parent.append(line);
  box.scrollTop = box.scrollHeight;
  return line;
}

function logMessage(direction, text) {
  const now = new Date();
  const time = now.toLocaleTimeString("en-GB") + "." + String(now.getMilliseconds()).padStart(3, "0");
  addLine($("log"), `${time}  ${direction}  ${text}`);
}

function showCall(open, status) {
  $("start").disabled = open;
  for (const id of ["end", "text", "send"]) $(id).disabled = !open;
  $("status").textContent = status;
}

// ---------- Call ----------

function startCall() {
  if (call) return;
  const scheme = location.protocol === "https:" ? "wss" : "ws";
  const c = {
    ws: new WebSocket(`${scheme}://${location.host}/ws`),
    reply: null, // set while Legwork counts as talking
    dropping: false, // true while late pieces of an interrupted reply may still arrive
    ending: false, // the server has sent `end`
    recognition: null,
    restartTimer: 0,
  };
  call = c;
  $("notice").textContent = "";
  showCall(true, "Connecting");

  c.ws.onopen = () => {
    if (c !== call) return;
    showCall(true, `In call (${LANG})`);
    send(c, {
      type: "setup",
      sessionId: newId("VX"),
      accountSid: newId("AC"),
      parentCallSid: "",
      callSid: newId("CA"),
      from: "+18005550100",
      to: "+18005550101",
      forwardedFrom: "",
      callType: "PSTN",
      callerName: "",
      direction: "inbound",
      callStatus: "RINGING",
      customParameters: {},
    });
    startListening(c);
  };
  c.ws.onmessage = (event) => {
    if (c === call) receive(c, event.data);
  };
  c.ws.onclose = () => {
    if (c === call) endCall("Call ended: the server closed the connection");
  };
}

function endCall(status) {
  const c = call;
  if (!c) return;
  call = null; // first, so that callbacks caused by the lines below are ignored
  clearTimeout(c.restartTimer);
  if (c.recognition) c.recognition.abort();
  speechSynthesis.cancel();
  c.ws.close();
  $("interim").textContent = "";
  showCall(false, status);
}

function newId(prefix) {
  const bytes = crypto.getRandomValues(new Uint8Array(16));
  return prefix + Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
}

// ---------- Messages ----------

function send(c, message) {
  if (c.ws.readyState !== WebSocket.OPEN) return;
  const raw = JSON.stringify(message);
  c.ws.send(raw);
  logMessage("sent", raw);
}

function sendPrompt(c, text) {
  c.dropping = false;
  addLine($("lines"), `You: ${text}`);
  send(c, { type: "prompt", voicePrompt: text, lang: LANG, last: true });
}

function receive(c, raw) {
  logMessage("received", typeof raw === "string" ? raw : "(binary)");
  let message;
  try {
    message = JSON.parse(raw);
  } catch {
    return reject(c, "not JSON");
  }
  const type = message?.type;
  if (type === "text") {
    const { token, last = false } = message;
    if (typeof token !== "string") return reject(c, "text needs a string token");
    if (typeof last !== "boolean") return reject(c, "last must be true or false");
    for (const field of UNSUPPORTED_TEXT_FIELDS) {
      if (field in message) logMessage("note", `${field}: not supported in harness`);
    }
    receiveText(c, token, last);
  } else if (type === "end") {
    if ("handoffData" in message && typeof message.handoffData !== "string") {
      return reject(c, "handoffData must be a string");
    }
    receiveEnd(c);
  } else if (UNSUPPORTED_TYPES.includes(type)) {
    logMessage("note", `${type}: not supported in harness`);
  } else {
    reject(c, `unknown type ${JSON.stringify(type)}`);
  }
}

function reject(c, reason) {
  send(c, { type: "error", description: `Invalid message received: ${reason}` });
}

// ---------- Speaking ----------

function receiveText(c, token, last) {
  if (c.dropping || c.ending) return;
  // Text that arrives while an earlier reply is still playing joins it, so that nothing overlaps.
  c.reply ??= {
    buffer: "", // text that is not yet a whole sentence
    queue: [], // utterances not finished yet; holding them here stops Chrome from dropping their events
    finished: "", // sentences spoken to the end
    boundary: 0, // how far into the current sentence speech has reached
    startedAt: null,
    complete: false, // `last: true` has arrived
    line: addLine($("lines"), "Legwork: "),
  };
  const reply = c.reply;
  reply.line.textContent += token;
  reply.buffer += token;
  reply.complete = last;

  let sentence;
  while ((sentence = reply.buffer.match(/^[^]*?[.?!]\s+/))) {
    reply.buffer = reply.buffer.slice(sentence[0].length);
    speak(c, reply, sentence[0]);
  }
  if (last) speakRest(c, reply);
}

function speakRest(c, reply) {
  if (reply.buffer.trim()) speak(c, reply, reply.buffer);
  reply.buffer = "";
  finishIfDone(c, reply);
}

// `text` keeps its trailing space, so finished sentences join back into what was heard.
function speak(c, reply, text) {
  const utterance = new SpeechSynthesisUtterance(text);
  const voice = pickVoice();
  if (voice) utterance.voice = voice;
  utterance.lang = voice ? voice.lang : LANG;
  const isCurrent = () => c === call && reply === c.reply; // false once cancelled

  utterance.onstart = () => {
    if (isCurrent()) reply.startedAt ??= performance.now();
  };
  utterance.onboundary = (event) => {
    if (isCurrent() && event.name === "word") reply.boundary = event.charIndex;
  };
  utterance.onend = () => {
    if (!isCurrent()) return;
    reply.finished += text;
    next();
  };
  utterance.onerror = (event) => {
    if (!isCurrent()) return;
    $("notice").textContent = `Speech failed: ${event.error}`;
    next();
  };
  function next() {
    reply.queue.shift();
    reply.boundary = 0;
    finishIfDone(c, reply);
  }

  reply.queue.push(utterance);
  speechSynthesis.speak(utterance);
}

function finishIfDone(c, reply) {
  if (!reply.complete || reply.queue.length) return;
  c.reply = null;
  if (c.ending) endCall("Call ended by Legwork");
}

function pickVoice() {
  const tag = (voice) => voice.lang.replace("_", "-").toLowerCase();
  const wanted = LANG.toLowerCase();
  const voices = speechSynthesis.getVoices().filter((v) => tag(v).split("-")[0] === wanted.split("-")[0]);
  // Local first, because remote voices are less reliable about progress events. Then the exact accent.
  const score = (v) => (v.localService ? 2 : 0) + (tag(v) === wanted ? 1 : 0);
  return voices.sort((a, b) => score(b) - score(a))[0];
}

// Assumption: Twilio's page does not say whether queued speech finishes before `end` closes the call.
// We finish it, so that a farewell is heard.
function receiveEnd(c) {
  c.ending = true;
  if (!c.reply) return endCall("Call ended by Legwork");
  c.reply.complete = true;
  speakRest(c, c.reply);
}

function interrupt(c) {
  const reply = c.reply;
  c.reply = null; // first, so that events from the cancelled speech are ignored
  c.dropping = !reply.complete;
  const current = reply.queue[0]?.text ?? "";
  speechSynthesis.cancel();
  reply.line.textContent += " [interrupted]";
  // Both are empty or zero when no speech has played yet.
  send(c, {
    type: "interrupt",
    utteranceUntilInterrupt: (reply.finished + current.slice(0, reply.boundary)).trimEnd(),
    durationUntilInterruptMs: reply.startedAt === null ? 0 : Math.round(performance.now() - reply.startedAt),
  });
  // The server had already ended the call, so only the farewell was left to cut short.
  if (c.ending) endCall("Call ended by Legwork");
}

// ---------- Listening ----------

function startListening(c) {
  const Recognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!Recognition) {
    $("notice").textContent = "This browser has no speech recognition. Use the text box.";
    return;
  }
  const recognition = new Recognition();
  c.recognition = recognition;
  recognition.continuous = true;
  recognition.interimResults = true;
  recognition.lang = LANG;

  let blocked = false;
  let networkTrouble = false;

  recognition.onresult = (event) => {
    if (c !== call) return;
    if (networkTrouble) $("notice").textContent = "";
    networkTrouble = false;
    let interim = "";
    for (let i = event.resultIndex; i < event.results.length; i++) {
      const text = event.results[i][0].transcript.trim();
      if (!text) continue;
      if (c.reply) interrupt(c);
      if (c !== call) return; // interrupting a farewell ends the call
      if (event.results[i].isFinal) sendPrompt(c, text);
      else interim += text + " ";
    }
    $("interim").textContent = interim && `You: ${interim}`;
  };
  recognition.onerror = (event) => {
    if (c !== call) return;
    if (event.error in MIC_ERRORS) {
      blocked = true;
      $("notice").textContent = `${MIC_ERRORS[event.error]} You can still use the text box.`;
    } else if (event.error === "network") {
      networkTrouble = true;
      $("notice").textContent = "Speech recognition lost its network connection. Retrying.";
    }
  };
  // Chrome stops by itself after a silence.
  recognition.onend = () => {
    if (c !== call || blocked) return;
    $("interim").textContent = "";
    c.restartTimer = setTimeout(() => recognition.start(), networkTrouble ? 2000 : 100);
  };
  recognition.start();
}

// ---------- Controls ----------

$("start").onclick = startCall;
$("end").onclick = () => endCall("Call ended");
$("form").onsubmit = (event) => {
  event.preventDefault();
  const c = call;
  const text = $("text").value.trim();
  if (!text || !c || c.ws.readyState !== WebSocket.OPEN) return;
  $("text").value = "";
  if (c.reply) interrupt(c);
  if (c === call) sendPrompt(c, text);
};
window.addEventListener("pagehide", () => endCall("Call ended")); // or speech carries on after a reload
speechSynthesis.getVoices(); // Chrome loads voices in the background; ask early
