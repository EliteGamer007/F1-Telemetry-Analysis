import type { TimingSnapshot, TimingWeekend } from './weekendTiming';

export interface ArchiveMeeting {
  meeting_key: number;
  year: number;
  event: string;
  location: string;
  date: string;
}

export interface LoadedWeekend {
  weekend: TimingWeekend;
  snapshot: TimingSnapshot;
}

export type ArchiveJob = {
  status: 'pending' | 'ready' | 'failed';
  message: string;
  weekend?: ArchiveMeeting & Pick<TimingWeekend, 'sessions' | 'missing'>;
  snapshot?: TimingSnapshot;
};

export function archiveWeekend(meeting: NonNullable<ArchiveJob['weekend']>): TimingWeekend {
  return { ...meeting, round: -meeting.meeting_key, file: `archive-${meeting.year}-${meeting.meeting_key}` };
}
