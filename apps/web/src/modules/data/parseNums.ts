/** Nombres saisis à la main, séparés par des espaces, virgules ou points-virgules. Un mot n'est jamais ignoré :
 *  retirer une valeur décalerait les paires X/Y et donnerait un résultat faux. */
export function parseNums(text: string): { values: number[]; invalid: string[] } {
  const words = text.split(/[\s,;]+/).filter(Boolean)
  return { values: words.map(Number), invalid: words.filter((w) => !Number.isFinite(Number(w))) }
}
