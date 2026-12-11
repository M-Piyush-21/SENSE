import { useEffect, useState } from 'react';
import {
  Activity,
  BarChart3,
  Bot,
  BookOpen,
  Cpu,
  LayoutDashboard,
  Menu,
  Moon,
  Shield,
  Sun,
  X,
  Zap,
} from 'lucide-react';
import { OverviewPage } from './pages/OverviewPage';
import { LivePredictionPage } from './pages/LivePredictionPage';
import { SensorAnalyticsPage } from './pages/SensorAnalyticsPage';
import { ModelIntelligencePage } from './pages/ModelIntelligencePage';
import { AgentLabPage } from './pages/AgentLabPage';
import { EnergyIntelligencePage } from './pages/EnergyIntelligencePage';
import { PrivacyEthicsPage } from './pages/PrivacyEthicsPage';
import { ProjectInfoPage } from './pages/ProjectInfoPage';

const NAV_ITEMS = [
  { id: 'overview', label: 'Overview', icon: LayoutDashboard },
  { id: 'predict', label: 'Live Prediction', icon: Activity },
  { id: 'analytics', label: 'Sensor Analytics', icon: BarChart3 },
  { id: 'models', label: 'Model Intelligence', icon: Cpu },
  { id: 'agents', label: 'Agent Lab', icon: Bot },
  { id: 'energy', label: 'Energy Intelligence', icon: Zap },
  { id: 'privacy', label: 'Privacy & Ethics', icon: Shield },
  { id: 'info', label: 'Project Information', icon: BookOpen },
] as const;

type PageId = (typeof NAV_ITEMS)[number]['id'];

export function App() {
  const [activePage, setActivePage] = useState<PageId>('overview');
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [theme, setTheme] = useState<'light' | 'dark'>(() => {
    const saved = localStorage.getItem('sense-color-scheme');
    if (saved === 'light' || saved === 'dark') return saved;
    return window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
  });

  useEffect(() => {
    const meta = document.querySelector('meta[name="color-scheme"]');
    if (meta) meta.setAttribute('content', theme);
    localStorage.setItem('sense-color-scheme', theme);
  }, [theme]);

  const toggleTheme = () => setTheme((prev) => (prev === 'light' ? 'dark' : 'light'));

  const renderPage = () => {
    switch (activePage) {
      case 'overview':
        return <OverviewPage onNavigate={(p) => setActivePage(p as PageId)} />;
      case 'predict':
        return <LivePredictionPage />;
      case 'analytics':
        return <SensorAnalyticsPage />;
      case 'models':
        return <ModelIntelligencePage />;
      case 'agents':
        return <AgentLabPage />;
      case 'energy':
        return <EnergyIntelligencePage />;
      case 'privacy':
        return <PrivacyEthicsPage />;
      case 'info':
        return <ProjectInfoPage />;
    }
  };

  return (
    <div className="min-h-screen flex flex-col lg:flex-row">
      {/* Mobile Header */}
      <header className="lg:hidden flex items-center justify-between px-4 py-3 border-b border-[var(--border-subtle)] bg-[var(--bg-surface)]">
        <div>
          <span className="font-semibold tracking-tight text-base">SENSE</span>
          <span className="text-xs text-[var(--text-secondary)] ml-2">Occupancy Intelligence</span>
        </div>
        <div className="flex items-center gap-2">
          <button
            onClick={toggleTheme}
            aria-label="Toggle color theme"
            className="p-2 rounded-lg border border-[var(--border-subtle)] cursor-pointer"
          >
            {theme === 'light' ? <Moon className="w-4 h-4" /> : <Sun className="w-4 h-4" />}
          </button>
          <button
            onClick={() => setMobileMenuOpen(!mobileMenuOpen)}
            aria-label="Toggle navigation menu"
            className="p-2 rounded-lg border border-[var(--border-subtle)] cursor-pointer"
          >
            {mobileMenuOpen ? <X className="w-4 h-4" /> : <Menu className="w-4 h-4" />}
          </button>
        </div>
      </header>

      {/* Sidebar */}
      <aside
        className={`${
          mobileMenuOpen ? 'block' : 'hidden'
        } lg:flex lg:flex-col lg:w-64 lg:shrink-0 border-r border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4 justify-between`}
      >
        <div className="space-y-6">
          <div className="hidden lg:block px-2 pt-1">
            <div className="flex items-center justify-between">
              <span className="text-lg font-bold tracking-tight">SENSE</span>
              <button
                onClick={toggleTheme}
                aria-label="Toggle color theme"
                className="p-1.5 rounded-lg border border-[var(--border-subtle)] hover:bg-[var(--bg-subtle)] cursor-pointer"
              >
                {theme === 'light' ? <Moon className="w-3.5 h-3.5" /> : <Sun className="w-3.5 h-3.5" />}
              </button>
            </div>
            <p className="text-xs font-medium text-[var(--accent-sage)] mt-0.5">
              Privacy-First Occupancy Intelligence
            </p>
            <p className="text-[11px] text-[var(--text-secondary)] mt-1">
              Understand spaces. Not identities.
            </p>
          </div>

          <nav aria-label="Primary Navigation" className="space-y-1">
            {NAV_ITEMS.map((item) => {
              const Icon = item.icon;
              const active = activePage === item.id;
              return (
                <button
                  key={item.id}
                  onClick={() => {
                    setActivePage(item.id);
                    setMobileMenuOpen(false);
                  }}
                  className={`w-full flex items-center gap-3 px-3 py-2 rounded-lg text-sm font-medium transition-colors cursor-pointer ${
                    active
                      ? 'bg-[var(--accent-sage-soft)] text-[var(--accent-sage-text)]'
                      : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-subtle)]'
                  }`}
                >
                  <Icon className="w-4 h-4 shrink-0" />
                  <span>{item.label}</span>
                </button>
              );
            })}
          </nav>
        </div>

        <div className="hidden lg:block pt-4 border-t border-[var(--border-subtle)] px-2 text-[11px] text-[var(--text-secondary)]">
          <div>UCI Occupancy Proxy</div>
          <div>Camera-Free · Local Simulation</div>
        </div>
      </aside>

      {/* Main Content */}
      <main className="flex-1 min-w-0 p-4 sm:p-6 lg:p-8 max-w-7xl mx-auto w-full">
        {renderPage()}
      </main>
    </div>
  );
}

export default App;

