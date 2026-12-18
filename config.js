// Configuration of the PWA. Nothing here is secret.
//  - SUPABASE_URL: empty = local mode, the inspections stay in this browser (IndexedDB), no login.
//  - SUPABASE_KEY: the *publishable* key; Row Level Security protects the data.
// The analysis itself runs in this browser (engine.js): no server is needed for it.
export const CONFIG = {
  SUPABASE_URL: "https://eobrkywxnzqfrmklkvgf.supabase.co",
  SUPABASE_KEY: "sb_publishable_hL5z3ZuoPLx-GbjkLMqLwA_s8F77Xe-",
};
