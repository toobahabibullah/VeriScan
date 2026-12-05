import ScanWorkspace from "@/components/ScanWorkspace";

export default function Home() {
  return (
    <main className="mx-auto w-full max-w-6xl px-5 pb-16 pt-10 sm:px-8">
      <header className="mb-8 flex flex-col gap-4 sm:flex-row sm:items-end sm:justify-between">
        <div className="flex items-center gap-3">
          <div className="grid h-11 w-11 place-items-center rounded-xl bg-gradient-to-br from-cyan-300 to-blue-600 text-sm font-black text-slate-950 shadow-lg shadow-cyan-500/20">
            VS
          </div>
          <div>
            <h1 className="text-2xl font-semibold tracking-tight text-white sm:text-3xl">
              VeriScan AI
            </h1>
            <p className="text-sm text-slate-400">Tri-class image forensics screening</p>
          </div>
        </div>

        <div className="flex flex-wrap gap-2 text-[11px] text-slate-400">
          {["CNN + transfer learning", "Grad-CAM", "Metadata analysis", "PDF report"].map(
            (tag) => (
              <span
                key={tag}
                className="rounded-full border border-white/10 bg-white/[0.03] px-3 py-1"
              >
                {tag}
              </span>
            ),
          )}
        </div>
      </header>

      <div className="mb-6 rounded-xl border border-amber-400/20 bg-amber-400/[0.06] px-4 py-3 text-xs leading-relaxed text-amber-100/80">
        <strong className="font-semibold text-amber-200">Research prototype.</strong>{" "}
        VeriScan estimates whether an image <em>looks</em> authentic, AI-generated or
        manipulated based on patterns learned from its training data. It cannot prove
        authenticity and must not be used as sole evidence.
      </div>

      <ScanWorkspace />

      <footer className="mt-10 flex flex-wrap justify-between gap-2 border-t border-white/5 pt-5 text-xs text-slate-500">
        <span>ANN &amp; Deep Learning project · self-trained models, no paid AI APIs</span>
        <span>FastAPI · Next.js · PyTorch</span>
      </footer>
    </main>
  );
}
