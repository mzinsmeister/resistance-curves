/* Compile the catalog once. Each query word can match a different field. */
const AtlasSearch = (() => {
  const aliases = {
    'elbow-flexion': 'biceps curl',
    'knee-flexion': 'hamstring hamstrings leg curl',
    'knee-extension': 'quadriceps quads leg extension',
    'ankle-plantarflexion': 'calf calves raise',
    'ankle-dorsiflexion': 'tibialis shin',
  };

  function normalize(value) {
    return value.normalize('NFKD').replace(/\p{M}/gu, '').toLowerCase();
  }

  function words(value) {
    return normalize(value).match(/[a-z0-9]+/g) || [];
  }

  function index({name, brand, slug, movement, movementLabel, shape, mechanism, kind, notes}) {
    const terms = new Set(words([name, brand, slug, movement, movementLabel, shape, mechanism, kind].join(' ')));
    // Keep both forms of e.g. PL-BI and MG-PL37. The slug also carries common
    // names absent from the model title, such as “preacher curl”.
    for (const token of words(name.replace(/[-‐‑]/g, ''))) terms.add(token);
    terms.add(words(brand).join(''));
    if (brand === 'Hammer Strength') terms.add('hs');
    if (terms.has('pulldown')) terms.add('lat');
    if (terms.has('dip') || terms.has('dips')) terms.add('triceps');
    return {
      terms: [...terms],
      aliases: words(aliases[movement] || ''),
      notes: new Set(words(notes || '')),
    };
  }

  // A single insertion, deletion, substitution or adjacent transposition.
  // Never fuzzy-match numbers or short codes like IL, BP or PL.
  function near(a, b) {
    if (a.length < 4 || b.length < 4 || Math.abs(a.length - b.length) > 1 || /\d/.test(a + b)) return false;
    if (a.length > b.length) [a, b] = [b, a];
    let i = 0;
    while (i < a.length && a[i] === b[i]) i++;
    if (a.length !== b.length) return a.slice(i) === b.slice(i + 1);
    return a.slice(i + 1) === b.slice(i + 1) ||
      (a[i] === b[i + 1] && a[i + 1] === b[i] && a.slice(i + 2) === b.slice(i + 2));
  }

  function score(entry, word) {
    if (entry.terms.includes(word)) return 5;
    if (entry.terms.some(t => t.startsWith(word))) return 4;
    if ((word.length >= 4 || /\d/.test(word)) && entry.terms.some(t => t.includes(word))) return 3;
    if (entry.aliases.some(t => t.startsWith(word))) return 2;
    if (entry.terms.some(t => near(word, t)) || entry.aliases.some(t => near(word, t))) return 1;
    return 0;
  }

  function search(entries, query) {
    const terms = [...new Set(words(query))].filter(t => t !== 'machine' && t !== 'machines');
    const matches = new Map();
    const fuzzy = new Map();
    const notes = new Map();
    for (const [key, entry] of entries) {
      let total = 0;
      let tier = matches;
      for (const word of terms) {
        const points = score(entry, word);
        if (!points) {
          if (!entry.notes.has(word)) {
            total = -1;
            break;
          }
          tier = notes;
        } else if (points === 1 && tier === matches) {
          tier = fuzzy;
        }
        total += points;
      }
      if (total >= 0) tier.set(key, total);
    }
    // Avoid incidental mentions in descriptions crowding out machine matches.
    if (matches.size) return matches;
    return fuzzy.size ? fuzzy : notes;
  }

  return {index, search};
})();
if (typeof module !== 'undefined') module.exports = AtlasSearch;
