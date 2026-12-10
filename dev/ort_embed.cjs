// Embed dataset.json with ORT q8 + Nomic task prefixes and dump vectors for comparison.
//
// Optional dev tool. Requires the transformers.js package used by opencode-mem:
//   TRANSFORMERS_PATH=/path/to/node_modules/@huggingface/transformers \
//   ORT_CACHE_DIR=/path/to/model-cache node ort_embed.cjs
const fs = require("fs");
const os = require("os");
const path = require("path");

const TF = process.env.TRANSFORMERS_PATH;
if (!TF) {
  console.error(
    "Set TRANSFORMERS_PATH to the @huggingface/transformers package directory."
  );
  process.exit(1);
}

(async () => {
  const mod = require(TF);
  mod.env.allowLocalModels = true;
  mod.env.allowRemoteModels = false;
  mod.env.cacheDir =
    process.env.ORT_CACHE_DIR || path.join(os.homedir(), ".cache", "huggingface");

  const dir = __dirname;
  const ds = JSON.parse(fs.readFileSync(path.join(dir, "dataset.json"), "utf8"));
  const pipe = await mod.pipeline("feature-extraction", "Xenova/nomic-embed-text-v1", { dtype: "q8" });

  const embed = async (texts, prefix) => {
    const out = [];
    for (const t of texts) {
      const r = await pipe(prefix + t, { pooling: "mean", normalize: true });
      out.push(Array.from(r.data));
    }
    return out;
  };

  const docs = await embed(ds.docs, "search_document: ");
  const queries = await embed(ds.queries, "search_query: ");
  fs.writeFileSync(
    path.join(dir, "ort_vectors.json"),
    JSON.stringify({ model: "Xenova/nomic-embed-text-v1", dtype: "q8", docs, queries })
  );
  console.log(`wrote ort_vectors.json docs=${docs.length} queries=${queries.length} dims=${docs[0].length}`);
  await pipe.dispose?.();
  process.exit(0);
})().catch((e) => { console.error("ERR", e.stack || e.message); process.exit(1); });
