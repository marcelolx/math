/* Live catalogue search, dynamic category & status filtering, sort, and URL sync */
(function () {
  const list = document.getElementById("result-list");
  if (!list) return;

  const searchInput = document.getElementById("filter-search");
  const categorySelect = document.getElementById("filter-category");
  const statusSelect = document.getElementById("filter-status");
  const sortSelect = document.getElementById("filter-sort");
  const countEl = document.getElementById("results-count");
  const clearBtn = document.getElementById("clear-filters");
  const emptyEl = document.getElementById("empty-state");
  const emptyReset = document.getElementById("empty-reset");
  const rows = Array.from(list.querySelectorAll(".result-row"));

  // Hydrate initial state from URL parameters
  const params = new URLSearchParams(window.location.search);
  if (params.has("q") && searchInput) searchInput.value = params.get("q");
  if (params.has("category") && categorySelect) {
    const c = params.get("category");
    if ([...categorySelect.options].some((o) => o.value === c)) categorySelect.value = c;
  }
  if (params.has("status") && statusSelect) {
    const st = params.get("status");
    if ([...statusSelect.options].some((o) => o.value === st)) statusSelect.value = st;
  }
  if (params.has("sort") && sortSelect) {
    const so = params.get("sort");
    if ([...sortSelect.options].some((o) => o.value === so)) sortSelect.value = so;
  }

  function applySort() {
    if (!sortSelect) return;
    const mode = sortSelect.value;
    const sorted = rows.slice().sort((a, b) => {
      if (mode === "oldest") {
        return (a.dataset.date || "").localeCompare(b.dataset.date || "") ||
               Number(a.dataset.num || 0) - Number(b.dataset.num || 0);
      }
      if (mode === "category") {
        return (a.dataset.categoryOrder || "99").localeCompare(b.dataset.categoryOrder || "99") ||
               Number(a.dataset.num || 0) - Number(b.dataset.num || 0);
      }
      // Default: newest first (date desc, then entry num desc)
      return (b.dataset.date || "").localeCompare(a.dataset.date || "") ||
             Number(b.dataset.num || 0) - Number(a.dataset.num || 0);
    });
    const frag = document.createDocumentFragment();
    sorted.forEach((r) => frag.appendChild(r));
    list.appendChild(frag);
  }

  function updateUrl(q, cat, st, sort) {
    const u = new URL(window.location.href);
    if (q) u.searchParams.set("q", q); else u.searchParams.delete("q");
    if (cat && cat !== "all") u.searchParams.set("category", cat); else u.searchParams.delete("category");
    if (st && st !== "all") u.searchParams.set("status", st); else u.searchParams.delete("status");
    if (sort && sort !== "newest") u.searchParams.set("sort", sort); else u.searchParams.delete("sort");
    window.history.replaceState(null, "", u.pathname + u.search + u.hash);
  }

  function applyFilters() {
    const q = (searchInput ? searchInput.value : "").trim().toLowerCase();
    const terms = q ? q.split(/\s+/).filter(Boolean) : [];
    const cat = categorySelect ? categorySelect.value : "all";
    const st = statusSelect ? statusSelect.value : "all";
    const sort = sortSelect ? sortSelect.value : "newest";

    let visible = 0;
    for (const row of rows) {
      const rCat = row.dataset.category || "";
      const rSt = row.dataset.status || "";
      const hay = row.dataset.search || "";
      const okCat = cat === "all" || rCat === cat;
      const okSt = st === "all" || rSt === st;
      const okQ = terms.length === 0 || terms.every((t) => hay.includes(t));
      const show = okCat && okSt && okQ;
      row.hidden = !show;
      if (show) visible++;
    }

    const total = rows.length;
    const isFiltered = Boolean(q || cat !== "all" || st !== "all");
    if (countEl) {
      countEl.textContent = isFiltered
        ? `${visible} of ${total} ${total === 1 ? "entry" : "entries"}`
        : `${total} ${total === 1 ? "entry" : "entries"}`;
    }
    if (clearBtn) clearBtn.hidden = !isFiltered;
    if (emptyEl) emptyEl.hidden = visible > 0;
    updateUrl(q, cat, st, sort);
  }

  function resetFilters() {
    if (searchInput) searchInput.value = "";
    if (categorySelect) categorySelect.value = "all";
    if (statusSelect) statusSelect.value = "all";
    applyFilters();
    if (searchInput) searchInput.focus();
  }

  if (searchInput) searchInput.addEventListener("input", applyFilters);
  if (categorySelect) categorySelect.addEventListener("change", applyFilters);
  if (statusSelect) statusSelect.addEventListener("change", applyFilters);
  if (sortSelect) sortSelect.addEventListener("change", () => { applySort(); applyFilters(); });
  if (clearBtn) clearBtn.addEventListener("click", resetFilters);
  if (emptyReset) emptyReset.addEventListener("click", resetFilters);

  // Keyboard shortcut: '/' focuses search, 'Escape' clears when focused
  document.addEventListener("keydown", (e) => {
    if (e.key === "/" && !e.metaKey && !e.ctrlKey && !e.altKey) {
      const tag = (document.activeElement && document.activeElement.tagName) || "";
      if (!["INPUT", "TEXTAREA", "SELECT"].includes(tag) && searchInput) {
        e.preventDefault();
        searchInput.focus();
      }
    } else if (e.key === "Escape" && document.activeElement === searchInput && searchInput.value) {
      searchInput.value = "";
      applyFilters();
    }
  });

  applySort();
  applyFilters();
})();
