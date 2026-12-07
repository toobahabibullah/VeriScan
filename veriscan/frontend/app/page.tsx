import ScanWorkspace from "@/components/ScanWorkspace";

export default function Home() {
  return (
    <main className="app-shell">
      <header className="site-header">
        <div className="brand">
          <div className="brand-mark" aria-hidden="true">
            VS
          </div>
          <h1>VeriScan AI</h1>
        </div>
        <p className="site-subtitle">Independent image-forensics screening</p>
      </header>
      <ScanWorkspace />
    </main>
  );
}
