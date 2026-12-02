interface TypolithLogoProps {
  width?: number;
  height?: number;
  className?: string;
}

/** Frameless constellation-quill emblem matching the Typolith artwork. */
export function TypolithLogo({ width = 27, height = 40, className }: TypolithLogoProps) {
  return (
    <svg
      width={width}
      height={height}
      viewBox="0 0 48 72"
      fill="none"
      className={className}
      aria-hidden="true"
    >
      {/* Split fountain-pen nib & lower silver feather vane */}
      <path
        d="M9.5 67.5L9.2 58.6L14.2 54.4L16.3 59.8L9.5 67.5Z"
        stroke="var(--logo-silver)"
        strokeWidth="1.5"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <path
        d="M9.5 67.5L13.1 60.4"
        stroke="var(--logo-silver)"
        strokeWidth="1.25"
        strokeLinecap="round"
      />
      <circle cx="13.8" cy="58.7" r="1.15" fill="var(--logo-gold)" />

      {/* Organic lower feather vane around shaft */}
      <path
        d="M12.2 55.2C10.8 47.5 11.4 38.8 14.4 30.8L17.9 35.1L15.4 37.8C17.2 38.3 18.8 39.2 20.1 40.3"
        stroke="var(--logo-silver)"
        strokeWidth="1.45"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <path
        d="M15.8 55.6C21.2 51.8 26.2 46.8 29.8 41.2L25.6 42.1L27.5 38.8L22.9 39.2"
        stroke="var(--logo-silver)"
        strokeWidth="1.4"
        strokeLinecap="round"
        strokeLinejoin="round"
      />

      {/* Sweeping central quill shaft (rachis) */}
      <path
        d="M13.8 58.7C20.2 43.8 28.8 25.4 40.6 5.2"
        stroke="var(--logo-silver)"
        strokeWidth="1.85"
        strokeLinecap="round"
      />

      {/* Upper constellation feather geometry (gold wireframe) */}
      <g stroke="var(--logo-gold)" strokeWidth="1.15" strokeLinecap="round" strokeLinejoin="round">
        {/* Outer silhouette */}
        <path d="M40.6 5.2L26.2 13.8L19.1 24.4L14.4 30.8" />
        <path d="M40.6 5.2L38.9 19.6L34.4 31.8L29.8 41.2" />
        {/* Internal triangulation */}
        <path d="M40.6 5.2L30.8 18.8L25.4 29.4L20.1 40.3" />
        <path d="M26.2 13.8L30.8 18.8L38.9 19.6" />
        <path d="M26.2 13.8L19.1 24.4L25.4 29.4L30.8 18.8" />
        <path d="M38.9 19.6L28.8 25.8L34.4 31.8" />
        <path d="M30.8 18.8L28.8 25.8L25.4 29.4L34.4 31.8" />
        <path d="M19.1 24.4L25.4 29.4L22.9 39.2" />
        <path d="M25.4 29.4L29.8 41.2" />
      </g>

      {/* Constellation nodes */}
      <circle cx="26.2" cy="13.8" r="2.2" fill="var(--logo-gold)" />
      <circle cx="38.9" cy="19.6" r="2.1" fill="var(--logo-gold)" />
      <circle cx="30.8" cy="18.8" r="1.45" fill="var(--logo-gold)" />
      <circle cx="19.1" cy="24.4" r="1.85" fill="var(--logo-silver)" />
      <circle cx="28.8" cy="25.8" r="1.65" fill="var(--logo-gold)" />
      <circle cx="34.4" cy="31.8" r="2.15" fill="var(--logo-gold)" />
      <circle cx="25.4" cy="29.4" r="1.4" fill="var(--logo-gold)" />
      <circle cx="22.9" cy="39.2" r="1.35" fill="var(--logo-gold)" />
      <circle cx="16.4" cy="48.2" r="1.3" fill="var(--logo-gold)" />
    </svg>
  );
}
