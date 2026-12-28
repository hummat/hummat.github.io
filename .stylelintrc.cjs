module.exports = {
  customSyntax: "postcss-scss",
  extends: ["stylelint-config-recommended-scss"],
  ignoreFiles: ["style.scss", "_site/**/*", "node_modules/**/*", "figures/**/*", "data/**/*", "images/**/*"],
  rules: {
    // Relax noisy style rules for legacy theme files; keep to basic syntax checks.
    // Keep what stylelint-config-recommended-scss 13 enabled and leave out what 18 added.
    "no-descending-specificity": true,
    "no-duplicate-selectors": true,
    "at-rule-no-deprecated": null,
    "declaration-property-value-keyword-no-deprecated": null,
    "media-type-no-deprecated": null,
    "nesting-selector-no-missing-scoping-root": null,
    "no-invalid-position-declaration": null,
    "property-no-deprecated": null,
    "selector-no-deprecated": null,
    "syntax-string-no-invalid": null,
    "color-hex-length": null,
    "selector-class-pattern": null,
    "selector-pseudo-element-no-unknown": [true, { ignorePseudoElements: ["ng-deep"] }],
    "alpha-value-notation": null,
    "color-function-notation": null,
    "value-keyword-case": null,
    "scss/no-global-function-names": null,
    "scss/comment-no-empty": null,
    "at-rule-no-vendor-prefix": null,
    "property-no-vendor-prefix": null,
    "keyframes-name-pattern": null,
    "declaration-block-no-shorthand-property-overrides": null
  }
};
