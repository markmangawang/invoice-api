import { GoogleGenAI, Type } from "@google/genai";

const MODEL = "gemini-3.1-flash-lite";
const MAX_PDF_BYTES = 4 * 1024 * 1024;
const MAX_ATTEMPTS = 3;
const RETRYABLE_STATUS = [500, 503];

const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY });

const INVOICE_SCHEMA = {
  type: Type.OBJECT,
  properties: {
    invoice_number: { type: Type.STRING, nullable: true },
    vendor_name: { type: Type.STRING, nullable: true },
    invoice_date: {
      type: Type.STRING,
      nullable: true,
      description: "Date in YYYY-MM-DD format",
    },
    currency: {
      type: Type.STRING,
      nullable: true,
      description: "ISO 4217 code such as USD or PHP",
    },
    subtotal: { type: Type.NUMBER, nullable: true },
    tax: { type: Type.NUMBER, nullable: true },
    total: { type: Type.NUMBER, nullable: true },
    line_items: {
      type: Type.ARRAY,
      items: {
        type: Type.OBJECT,
        properties: {
          description: { type: Type.STRING, nullable: true },
          quantity: { type: Type.NUMBER, nullable: true },
          unit_price: { type: Type.NUMBER, nullable: true },
          amount: { type: Type.NUMBER, nullable: true },
        },
        required: ["description", "amount"],
      },
    },
  },
  required: [
    "invoice_number",
    "vendor_name",
    "invoice_date",
    "currency",
    "subtotal",
    "tax",
    "total",
    "line_items",
  ],
};

const REQUIRED_FIELDS = [
  "invoice_number",
  "vendor_name",
  "invoice_date",
  "currency",
  "subtotal",
  "tax",
  "total",
];

export default async function handler(req, res) {
  if (req.method !== "POST") {
    return res.status(405).json({ error: "Method not allowed" });
  }

  if (req.headers["x-webhook-secret"] !== process.env.WEBHOOK_SECRET) {
    return res.status(401).json({ error: "Unauthorized" });
  }

  const { filename, pdf_url } = req.body ?? {};

  if (!filename || typeof filename !== "string") {
    return res.status(400).json({ error: "filename is required" });
  }

  if (filename.includes(",")) {
    return res.status(422).json({
      error: "Multiple attachment names received. Send one PDF per request.",
      source_file: filename,
    });
  }

  if (!isInvoicePdfName(filename)) {
    return res.status(422).json({
      error: "Skipped: filename must end in .pdf and contain 'invoice'.",
      source_file: filename,
    });
  }

  if (!pdf_url || typeof pdf_url !== "string") {
    return res.status(400).json({ error: "pdf_url is required" });
  }

  let pdfBase64;
  try {
    const pdfResponse = await fetch(pdf_url);
    if (!pdfResponse.ok) {
      return res
        .status(502)
        .json({ error: `PDF download failed with status ${pdfResponse.status}` });
    }
    const buffer = Buffer.from(await pdfResponse.arrayBuffer());
    if (buffer.length > MAX_PDF_BYTES) {
      return res.status(413).json({ error: "PDF exceeds 4 MB" });
    }
    if (buffer.subarray(0, 5).toString("latin1") !== "%PDF-") {
      return res.status(422).json({
        error: "Downloaded file is not a PDF.",
        source_file: filename,
      });
    }
    pdfBase64 = buffer.toString("base64");
  } catch (err) {
    console.error("PDF download error:", err);
    return res.status(502).json({ error: "Could not download PDF", detail: String(err) });
  }

  let invoice;
  try {
    const response = await callGeminiWithRetry(pdfBase64);
    invoice = JSON.parse(response.text);
  } catch (err) {
    console.error("Gemini error:", err);
    return res.status(502).json({
      error: "Gemini request or parsing failed",
      detail: String(err?.message ?? err),
    });
  }

  const flags = validateInvoice(invoice);

  return res.status(200).json({
    ok: flags.length === 0,
    source_file: filename,
    flags: flags.join("; "),
    invoice,
  });
}

function isInvoicePdfName(name) {
  return /\.pdf$/i.test(name.trim()) && /invoice/i.test(name);
}

async function callGeminiWithRetry(pdfBase64) {
  let lastError;

  for (let attempt = 1; attempt <= MAX_ATTEMPTS; attempt++) {
    try {
      return await ai.models.generateContent({
        model: MODEL,
        contents: [
          { inlineData: { mimeType: "application/pdf", data: pdfBase64 } },
          {
            text: "Extract the invoice fields. Copy values exactly as printed. Use null for any field that is not on the document. Do not guess.",
          },
        ],
        config: {
          responseMimeType: "application/json",
          responseSchema: INVOICE_SCHEMA,
          temperature: 0,
        },
      });
    } catch (err) {
      lastError = err;
      const status = Number(err?.status ?? err?.code);
      const retryable = RETRYABLE_STATUS.includes(status);
      console.error(`Gemini attempt ${attempt} failed (status ${status})`);

      if (!retryable || attempt === MAX_ATTEMPTS) {
        throw err;
      }
      await new Promise((resolve) => setTimeout(resolve, 2000 * attempt));
    }
  }

  throw lastError;
}

function validateInvoice(invoice) {
  const flags = [];
  const round = (n) => Math.round(n * 100) / 100;

  for (const field of REQUIRED_FIELDS) {
    const value = invoice[field];
    if (value === null || value === undefined || value === "") {
      flags.push(`missing ${field}`);
    }
  }

  if (
    Array.isArray(invoice.line_items) &&
    invoice.line_items.length > 0 &&
    typeof invoice.subtotal === "number"
  ) {
    const lineSum = invoice.line_items.reduce(
      (sum, item) => sum + (typeof item.amount === "number" ? item.amount : 0),
      0
    );
    if (round(lineSum) !== round(invoice.subtotal)) {
      flags.push(
        `line items sum to ${round(lineSum)} but subtotal is ${invoice.subtotal}`
      );
    }
  }

  if (
    typeof invoice.subtotal === "number" &&
    typeof invoice.tax === "number" &&
    typeof invoice.total === "number" &&
    round(invoice.subtotal + invoice.tax) !== round(invoice.total)
  ) {
    flags.push(
      `subtotal plus tax is ${round(invoice.subtotal + invoice.tax)} but total is ${invoice.total}`
    );
  }

  if (
    invoice.invoice_date &&
    !/^\d{4}-\d{2}-\d{2}$/.test(invoice.invoice_date)
  ) {
    flags.push("invoice_date is not in YYYY-MM-DD format");
  }

  return flags;
}