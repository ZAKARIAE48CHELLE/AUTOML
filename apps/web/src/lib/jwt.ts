/** Vrai si le jeton d'accès (JWT) est périmé. Un jeton illisible (ex. jeton du mode simulé) n'est pas jugé ici : le serveur décide. */
export function isExpired(token: string, now = Date.now()): boolean {
  try {
    const body = token.split('.')[1].replace(/-/g, '+').replace(/_/g, '/')
    const { exp } = JSON.parse(atob(body)) as { exp?: number }
    return typeof exp === 'number' && exp * 1000 <= now
  } catch { return false }
}
