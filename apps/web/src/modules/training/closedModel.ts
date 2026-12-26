import { ADMIN } from '@contracts/src'

interface Closed { id: string; deep_learning?: boolean }
/** Pourquoi E2 ferme un modèle du catalogue : la porte G-DL ne concerne que le deep learning. */
export function closedReason(m: Closed): { short: string; long: string } {
  if (m.deep_learning) return { short: 'fermé (G-DL)', long: 'Fermé : porte G-DL non validée.' }
  if (ADMIN.models.some((a) => a.id === m.id)) return { short: 'sans code d’entraînement', long: 'Déclaré dans Admin sans code d’entraînement : son identifiant ne correspond à aucun algorithme pris en charge.' }
  return { short: 'pas encore disponible', long: 'Pas encore disponible à l’entraînement.' }
}
