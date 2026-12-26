/** Nombres saisis à la main, séparés par des espaces, virgules ou points-virgules. Un mot n'est jamais ignoré :
 *  retirer une valeur décalerait les paires X/Y et donnerait un résultat faux.
 *  « 2,5 » peut être un nombre décimal ou deux valeurs : signalé dans `ambiguous`, jamais deviné. « 2, 5 », « 1,2,3 » et « 1.5,2.5 » sont clairs. */
export function parseNums(text: string): { values: number[]; invalid: string[]; ambiguous: string[] } {
  const groups = text.split(/[\s;]+/).map((g) => g.replace(/^,+|,+$/g, '')).filter(Boolean)
  const words = groups.flatMap((g) => g.split(',')).filter(Boolean)
  return {
    values: words.map(Number),
    invalid: words.filter((w) => !Number.isFinite(Number(w))),
    ambiguous: groups.filter((g) => /^[+-]?\d+,\d+$/.test(g)),
  }
}
