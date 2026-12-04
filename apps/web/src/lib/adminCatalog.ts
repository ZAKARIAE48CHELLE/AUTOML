// Charge les déclarations du service admin et les fusionne dans les catalogues partagés (@contracts).
// Appelé avant le premier rendu, puis après chaque modification dans la page Admin.
import { applyAdminCatalog } from '@contracts/src'
import { adminApi } from '@/api/admin'

/** Dernière erreur de chargement (affichée dans la page Admin) ; null si tout va bien. */
export let adminCatalogError: string | null = null

export async function loadAdminCatalog(): Promise<void> {
  try {
    applyAdminCatalog(await adminApi.catalog())
    adminCatalogError = null
  } catch (e) {
    // L'application reste utilisable avec les catalogues de base ; la page Admin montre l'erreur.
    adminCatalogError = e instanceof Error ? e.message : String(e)
  }
}
