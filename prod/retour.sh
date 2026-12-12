#!/bin/sh
# Retour à l'encodeur CPU de la prod (strata-vision, 300 jetons) : remet la config d'avant prod/appliquer.py --ecrire.
# Le redémarrage reste à faire à la main (quand rien n'est en cours) : systemctl --user restart agent-local-modele.service
set -e
[ -n "$STRATA_CONFIG" ] || STRATA_CONFIG=$(sed -n "s/^STRATA_CONFIG=//p" "$(dirname "$0")/../local.env" 2>/dev/null)
C=${STRATA_CONFIG:?STRATA_CONFIG non défini (local.env)}
[ -f "$C.avant-igpu" ] || { echo "pas de $C.avant-igpu : rien à remettre"; exit 1; }
cp -p "$C" "$C.igpu"            # la version iGPU, gardée pour comparer
cp -p "$C.avant-igpu" "$C"
echo "config remise (version iGPU gardée dans $C.igpu). À faire : systemctl --user restart agent-local-modele.service"
