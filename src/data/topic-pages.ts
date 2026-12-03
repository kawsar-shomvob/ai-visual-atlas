import { buildTopicPage } from '../lib/topic-pages';
import { labs } from './labs';
import { paths } from './paths';
import { resources } from './resources';
import { sources } from './sources';
import { topicIds } from './topics';

/** The data for each topic page, in the order of `topicIds`. */
export const topicPages = topicIds.map((id) => buildTopicPage(id, { sources, resources, labs, paths }));
